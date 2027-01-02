#include "ooo/rhi_metal.h"
#include "ooo/engine_paths.h"
#include "ooo/vio_capture.h"
#include "ooo/vio_font.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_sdf_gi.h"
#include "ooo/vio_vsm.h"
#include "ooo/vio_gpu_scene.h"
#include "ooo/ddc.h"
#include "ooo/telemetry.h"
#include "ue/Engine/Engine.h"

#define FVector Carbon_FVector
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#undef FVector

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mach-o/dyld.h>
#include <mutex>
#include <spawn.h>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

extern char** environ;

namespace fs = std::filesystem;

namespace ooo {
namespace {

// Issue #63: Safe argv-based subprocess helper (replaces brittle popen/std::system shell calls)
static int RunSubprocessCapture(const std::vector<std::string>& args,
                                std::string* out_stdout,
                                std::string* out_stderr) {
    if (args.empty()) return -1;
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (out_stdout && pipe(out_pipe) != 0) return -1;
    if (out_stderr && pipe(err_pipe) != 0) {
        if (out_pipe[0] >= 0) { close(out_pipe[0]); close(out_pipe[1]); }
        return -1;
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (out_stdout) {
        posix_spawn_file_actions_addclose(&actions, out_pipe[0]);
        posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&actions, out_pipe[1]);
    } else {
        posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    }
    if (out_stderr) {
        posix_spawn_file_actions_addclose(&actions, err_pipe[0]);
        posix_spawn_file_actions_adddup2(&actions, err_pipe[1], STDERR_FILENO);
        posix_spawn_file_actions_addclose(&actions, err_pipe[1]);
    } else {
        posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    }

    std::vector<char*> argv;
    argv.reserve(args.size() + 1u);
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);

    pid_t pid = 0;
    const int sp_rc = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (out_pipe[1] >= 0) close(out_pipe[1]);
    if (err_pipe[1] >= 0) close(err_pipe[1]);

    if (sp_rc != 0) {
        if (out_pipe[0] >= 0) close(out_pipe[0]);
        if (err_pipe[0] >= 0) close(err_pipe[0]);
        return -1;
    }
    auto drainFd = [](int fd, std::string* dst) {
        if (fd < 0) return;
        char buf[1024];
        ssize_t n = 0;
        while ((n = read(fd, buf, sizeof(buf))) > 0) {
            if (dst) dst->append(buf, static_cast<size_t>(n));
        }
        close(fd);
    };
    drainFd(out_pipe[0], out_stdout);
    drainFd(err_pipe[0], out_stderr);
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static const std::string& ResolveMetalCliPath() {
    static std::string s_path = []() -> std::string {
        std::string out;
        if (RunSubprocessCapture({"xcrun", "-sdk", "macosx", "-f", "metal"}, &out, nullptr) != 0) {
            return {};
        }
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
        std::error_code ec;
        if (out.empty() || !fs::is_regular_file(out, ec)) return {};
        // One-shot toolchain health probe so machines without MetalToolchain never spam temp files
        std::string ver_out;
        if (RunSubprocessCapture({out, "--version"}, &ver_out, nullptr) != 0) {
            return {};
        }
        return out;
    }();
    return s_path;
}

static id<MTLLibrary> CompileMslToMetalLibrary(id<MTLDevice> device,
                                               const std::string& msl_source,
                                               bool metal3,
                                               NSError** out_err) {
    if (!device || msl_source.empty()) return nil;
    auto& ddc = DerivedDataCache::Get();
    const bool use_ddc = ddc.IsEnabled();
    const std::string ddc_key = use_ddc
        ? DerivedDataCache::ComputeKey("metal_lib_v2", msl_source.data(), msl_source.size(), metal3 ? 30u : 24u)
        : std::string();

    // 1. Instant DDC hit: load precompiled .metallib directly via newLibraryWithData (~0.4 ms!)
    if (use_ddc && !ddc_key.empty()) {
        std::vector<uint8_t> lib_bytes;
        if (ddc.Get(ddc_key, lib_bytes) && !lib_bytes.empty()) {
            dispatch_data_t dd = dispatch_data_create(
                lib_bytes.data(), lib_bytes.size(), dispatch_get_global_queue(QOS_CLASS_UTILITY, 0),
                DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            NSError* loadErr = nil;
            id<MTLLibrary> lib = [device newLibraryWithData:dd error:&loadErr];
            if (lib) return lib;
        }
    }

    // 2. Offline compile MSL -> .metallib via posix_spawn metal CLI & store in BLAKE3 DDC
    const std::string& metal_bin = ResolveMetalCliPath();
    if (use_ddc && !ddc_key.empty() && !metal_bin.empty()) {
        std::error_code ec;
        const std::string uid = Uuid7::New().ToString();
        fs::path tmp_dir = fs::temp_directory_path(ec);
        if (ec) tmp_dir = "/tmp";
        fs::path in_p = tmp_dir / ("ooo_msl_" + uid + ".metal");
        fs::path out_p = tmp_dir / ("ooo_msl_" + uid + ".metallib");
        bool wrote = false;
        {
            std::ofstream ofs(in_p, std::ios::binary | std::ios::trunc);
            if (ofs) {
                ofs.write(msl_source.data(), static_cast<std::streamsize>(msl_source.size()));
                wrote = ofs.good();
            }
        }
        if (wrote) {
            std::vector<std::string> args = {metal_bin};
            if (metal3) args.push_back("-std=metal3.0");
            args.push_back("-ffast-math");
            const std::string inc_dir = ResolveEngineFilePath("src/rhi/metal/shaders");
            if (!inc_dir.empty() && fs::is_directory(inc_dir, ec)) {
                args.push_back("-I");
                args.push_back(inc_dir);
            }
            args.push_back(in_p.string());
            args.push_back("-o");
            args.push_back(out_p.string());
            std::string stderr_out;
            const int rc = RunSubprocessCapture(args, nullptr, &stderr_out);
            if (!stderr_out.empty() && rc != 0) {
                Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Warning,
                    "Offline metal CLI compile warnings/errors: " + stderr_out.substr(0, 512));
            }
            if (rc == 0 && fs::is_regular_file(out_p, ec)) {
                std::ifstream ifs(out_p, std::ios::binary | std::ios::ate);
                if (ifs) {
                    const std::streamsize sz = ifs.tellg();
                    if (sz > 0) {
                        std::vector<uint8_t> lib_bytes(static_cast<size_t>(sz));
                        ifs.seekg(0);
                        if (ifs.read(reinterpret_cast<char*>(lib_bytes.data()), sz)) {
                            ddc.Put(ddc_key, lib_bytes.data(), lib_bytes.size());
                            fs::remove(in_p, ec);
                            fs::remove(out_p, ec);
                            dispatch_data_t dd = dispatch_data_create(
                                lib_bytes.data(), lib_bytes.size(),
                                dispatch_get_global_queue(QOS_CLASS_UTILITY, 0),
                                DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                            NSError* loadErr = nil;
                            id<MTLLibrary> lib = [device newLibraryWithData:dd error:&loadErr];
                            if (lib) return lib;
                        }
                    }
                }
            }
        }
        fs::remove(in_p, ec);
        fs::remove(out_p, ec);
    }

    // 3. Runtime Metal source compilation fallback (Issue #63: guard macOS 15 mathMode API!)
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeFast;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
    }
    if (metal3) {
        if (@available(macOS 13.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_0;
        }
    }
    NSString* nsSrc = [NSString stringWithUTF8String:msl_source.c_str()];
    return [device newLibraryWithSource:nsSrc options:opts error:out_err];
}

struct alignas(16) HudVertexGpu {
    float pos[2];
    float uv[2];
    float color[4];
    uint32_t is_text;
    uint32_t pad[3];
};

struct SkinParamsGpu {
    uint32_t vertex_count;
    uint32_t bone_count;
    uint32_t morph_delta_count;
    uint32_t pad;
};

struct CachedMeshBuffers {
    id<MTLBuffer> vbuf = nil;
    id<MTLBuffer> prev_pos_buf = nil;
    id<MTLBuffer> ibuf = nil;
    uint32_t vcount = 0;
    uint32_t icount = 0;
    uint64_t revision = 0;
    uint64_t gpu_bytes = 0;
    bool use_16bit_indices = false;
    bool is_skinned_inst = false;
    bool has_prev_pos = false;
    bool prev_pose_valid = false;
    Uuid7 bound_asset_id;
    uint64_t bound_asset_revision = 0;
    uint64_t last_skinned_frame = 0;
    uint64_t last_drawn_frame = 0;
    uint64_t deform_revision = 0;
    uint64_t last_pose_morph_hash = 0;
    FBox local_bounds;
    std::string dedup_key;
};

struct CachedSkinnedAsset {
    id<MTLBuffer> base_vbuf = nil;
    id<MTLBuffer> ibuf = nil;
    uint32_t vcount = 0;
    uint32_t icount = 0;
    uint64_t upload_revision = 0;
    uint64_t gpu_bytes = 0;
    bool use_16bit_indices = false;
    FBox local_bounds;
    std::string dedup_key;
};

struct VsmCasterKey {
    uint32_t actor_pick_id = 0;
    Uuid7    mesh_id;
    uint32_t first_index = 0;
    uint32_t index_count = 0;
    uint32_t ordinal = 0;
    bool operator==(const VsmCasterKey& o) const {
        return actor_pick_id == o.actor_pick_id && mesh_id == o.mesh_id &&
               first_index == o.first_index && index_count == o.index_count && ordinal == o.ordinal;
    }
};

struct VsmCasterKeyHash {
    size_t operator()(const VsmCasterKey& k) const {
        size_t h = static_cast<size_t>(k.actor_pick_id) * 14695981039346656037ULL;
        h ^= std::hash<Uuid7>{}(k.mesh_id) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (static_cast<size_t>(k.first_index) << 32) ^ static_cast<size_t>(k.index_count);
        h ^= static_cast<size_t>(k.ordinal) * 1099511628211ULL;
        return h;
    }
};

struct VsmCasterRecord {
    uint64_t state_hash = 0;
    FBox world_bounds;
    std::vector<FBox> instance_bounds;
    std::vector<uint64_t> instance_hashes;
};

static inline void ExpandBoxPointMtl(FBox& box, const FVector& p) {
    if (!box.IsValid) {
        box.Min = p;
        box.Max = p;
        box.IsValid = true;
    } else {
        box.Min.X = std::min(box.Min.X, p.X);
        box.Min.Y = std::min(box.Min.Y, p.Y);
        box.Min.Z = std::min(box.Min.Z, p.Z);
        box.Max.X = std::max(box.Max.X, p.X);
        box.Max.Y = std::max(box.Max.Y, p.Y);
        box.Max.Z = std::max(box.Max.Z, p.Z);
    }
}

static inline FBox TransformLocalBoxMtl(const FBox& local, const GpuMat4& m) {
    FBox out{};
    if (!local.IsValid) return out;
    const double xs[2] = {local.Min.X, local.Max.X};
    const double ys[2] = {local.Min.Y, local.Max.Y};
    const double zs[2] = {local.Min.Z, local.Max.Z};
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                const double wx = static_cast<double>(m.m[0]) * xs[ix] + static_cast<double>(m.m[4]) * ys[iy] +
                                  static_cast<double>(m.m[8]) * zs[iz] + static_cast<double>(m.m[12]);
                const double wy = static_cast<double>(m.m[1]) * xs[ix] + static_cast<double>(m.m[5]) * ys[iy] +
                                  static_cast<double>(m.m[9]) * zs[iz] + static_cast<double>(m.m[13]);
                const double wz = static_cast<double>(m.m[2]) * xs[ix] + static_cast<double>(m.m[6]) * ys[iy] +
                                  static_cast<double>(m.m[10]) * zs[iz] + static_cast<double>(m.m[14]);
                ExpandBoxPointMtl(out, FVector(wx, wy, wz));
            }
        }
    }
    return out;
}

struct alignas(16) SdfGiUniformsGpu {
    float    bounds_min[4];       // xyz = SDF min cm, w = has_sdf (0/1)
    float    bounds_max[4];       // xyz = SDF max cm, w = 0
    float    probe_bounds_min[4]; // xyz = probe grid min cm, w = 0
    float    probe_bounds_max[4]; // xyz = probe grid max cm, w = 0
    uint32_t grid_dims[4];        // nx, ny, nz, total
};

struct alignas(16) GpuMeshletDrawParamsGpu {
    float    frustum_planes[6][4];
    float    lod_params[4];   // x=screen_err_px, y=proj_scale, z=viewport_h, w=max_scale
    float    object_bound[4]; // xyz=world center, w=world radius (uniform watertight LOD cut)
    uint32_t meshlet_count;
    uint32_t hiz_enabled;
    uint32_t hiz_mip_count;
    uint32_t cull_flags;      // bit0=enable backface cone culling, bit1=consume compacted visible_meshlet_ids
    uint32_t group_count;
    uint32_t max_visible_meshlets;
    uint32_t pad1;
    uint32_t pad2;
};

struct CachedMeshletMesh {
    static constexpr uint32_t kMaxMeshletLods = 8u;
    id<MTLBuffer> vbuf = nil;
    id<MTLBuffer> meshlet_buf = nil;
    id<MTLBuffer> group_buf = nil;
    id<MTLBuffer> meshlet_vert_buf = nil;
    id<MTLBuffer> meshlet_tri_buf = nil;
    uint32_t vert_count = 0;
    uint32_t meshlet_count = 0;
    uint32_t group_count = 0;
    uint32_t meshlet_vert_count = 0;
    uint32_t meshlet_tri_count = 0;
    uint64_t gpu_bytes = 0;
    float local_bound_center[3] = {0.f, 0.f, 0.f};
    float local_bound_radius = 0.f;
    float lod_bound_radius = 0.f;
    uint32_t lod_count = 1u;
    uint32_t lod_meshlet_counts[kMaxMeshletLods] = {};
    float lod_min_err[kMaxMeshletLods] = {};
    float lod_max_parent_err[kMaxMeshletLods] = {};
    bool has_untracked_lod = false;
};

struct alignas(16) GpuVisBufDrawDescCpu {
    GpuMat4  model;
    float    base_color[4];          // rgb=albedo tint, a=opacity
    float    mat_params[4];          // x=roughness, y=metallic, z=wet, w=actor_pick_id
    float    emissive_params[4];     // x=emissive_strength, y=packed_emissive_rgb_bits, z=vcol_mode, w=hw_srgb_flag
    float    bound_center_radius[4]; // xyz=world bound center, w=world bound radius
    uint32_t mesh_offsets[4];        // x=vert_off, y=meshlet_off, z=mvert_off, w=mtri_off
    uint32_t tex_indices[4];         // x=albedo_slot, y=normal_slot, z=mra_slot, w=material_feature_bitmask
    uint32_t meshlet_range[4];       // x=meshlet_count, y=first_task_base, z=rough_pack_mode, w=lod_count
};

struct alignas(16) GpuVisBufTaskCpu {
    uint32_t draw_idx;
    uint32_t local_meshlet_idx;
    uint32_t global_meshlet_idx;
    uint32_t pad;
};

struct alignas(16) GpuVisBufParamsCpu {
    float    frustum_planes[6][4];
    uint32_t width;
    uint32_t height;
    uint32_t total_meshlets;
    uint32_t draw_count;
    uint32_t cluster_light_count;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t flags; // bit0=tile_classify, bit1=resolve_depth, bit2=use_hw_icb, bit3=sky_aerial_active, bit4=surface_cache_active
    uint32_t max_tasks;
    float    proj_scale;
    float    sw_px_threshold;
    uint32_t rt_flags;
    float    cluster_error_px;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct alignas(16) IndirectCullUniformsGpu {
    float    frustum_planes[6][4];
    uint32_t record_count;
    uint32_t hiz_enabled;
    uint32_t pad0;
    uint32_t pad1;
};

struct alignas(16) IndirectCullUniformsExGpu {
    float    frustum_planes[6][4];
    GpuMat4  view_proj;
    float    screen_dims[4];
    uint32_t record_count;
    uint32_t hiz_enabled;
    uint32_t pad0;
    uint32_t pad1;
};

struct alignas(8) GpuIndirectMeshRefGpu {
    uint64_t vbuf;
    uint64_t ibuf32;
    uint64_t ibuf16;
    uint32_t use_16bit;
    uint32_t pad0;
};

struct alignas(16) GpuRtInstanceGeomGpu {
    uint64_t vbuf;
    uint64_t ibuf32;
    uint64_t ibuf16;
    uint64_t albedo_tex;
    float    tint_scale[4];
    uint32_t geom_info[4];
};
static_assert(sizeof(GpuRtInstanceGeomGpu) == 64, "GpuRtInstanceGeomGpu must be 64 bytes");

struct RtSubmeshKey {
    Uuid7    mesh_id;
    uint32_t first_index = 0u;
    uint32_t index_count = 0u;
    bool operator==(const RtSubmeshKey& o) const {
        return mesh_id == o.mesh_id && first_index == o.first_index && index_count == o.index_count;
    }
};

struct RtSubmeshKeyHash {
    size_t operator()(const RtSubmeshKey& k) const {
        size_t h = std::hash<Uuid7>{}(k.mesh_id);
        h ^= (static_cast<size_t>(k.first_index) * 0x9E3779B97F4A7C15ULL) + (h << 6) + (h >> 2);
        h ^= (static_cast<size_t>(k.index_count) * 0x517CC1B727220A95ULL) + (h << 6) + (h >> 2);
        return h;
    }
};

struct alignas(16) GpuIndirectTexIndicesGpu {
    uint32_t albedo_idx;
    uint32_t normal_idx;
    uint32_t rough_idx;
    uint32_t flags;
    uint32_t custom_tex[8];
};

struct alignas(16) VsmGpuUniformsGpu {
    GpuMat4  clipmap_vp[4];
    float    clipmap_extents[4];
    uint32_t params[4]; // x=enabled(0/1), y=pages_per_axis(128), z=phys_pages_per_axis(32), w=0
};

struct alignas(16) SurfaceCacheGpuUniformsGpu;

struct alignas(16) SurfaceCacheGpuUniformsGpu {
    float    bounds_min[4]; // xyz = probe grid min cm, w = enabled (0/1)
    float    bounds_max[4]; // xyz = probe grid max cm, w = sky_occ_strength
    uint32_t grid_dims[4];  // nx, ny, nz, total
};
static_assert(sizeof(SurfaceCacheGpuUniformsGpu) == 48, "SurfaceCacheGpuUniformsGpu layout must match shaders");

static bool IsMetalShaderValidationEnabled() {
    const char* env = std::getenv("MTL_SHADER_VALIDATION");
    return (env != nullptr && env[0] != '\0' && env[0] != '0');
}

static std::string DefaultShaderCachePath() {
    const std::string suffix = IsMetalShaderValidationEnabled() ? "_val" : "";
    if (const char* env_p = std::getenv("OOO_PSO_CACHE_PATH"); env_p && *env_p) {
        return std::string(env_p);
    }
    if (const char* ddc_p = std::getenv("OOO_DDC_DIR"); ddc_p && *ddc_p) {
        return std::string(ddc_p) + "/metal_pso_cache_v2" + suffix + ".metallib";
    }
    const char* home = std::getenv("HOME");
    std::string dir = home ? (std::string(home) + "/.cache/ooo") : "/tmp/ooo_cache";
    return dir + "/metal_pso_cache_v2" + suffix + ".metallib";
}

static void ExtractFrustumPlanesFromVP(const GpuMat4& vp, float out_planes[6][4]) {
    auto row = [&](int r, float out[4]) {
        out[0] = vp.m[0 * 4 + r];
        out[1] = vp.m[1 * 4 + r];
        out[2] = vp.m[2 * 4 + r];
        out[3] = vp.m[3 * 4 + r];
    };
    float r0[4], r1[4], r2[4], r3[4];
    row(0, r0); row(1, r1); row(2, r2); row(3, r3);
    auto setPlane = [&](int idx, float a, float b, float c, float d) {
        float len = std::sqrt(a * a + b * b + c * c);
        float inv = (len > 1e-6f) ? (1.0f / len) : 1.0f;
        out_planes[idx][0] = a * inv;
        out_planes[idx][1] = b * inv;
        out_planes[idx][2] = c * inv;
        out_planes[idx][3] = d * inv;
    };
    setPlane(0, r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]); // Left
    setPlane(1, r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]); // Right
    setPlane(2, r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]); // Bottom
    setPlane(3, r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]); // Top
    setPlane(4, r2[0],         r2[1],         r2[2],         r2[3]);         // Near (z >= 0)
    setPlane(5, r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]); // Far  (z <= w)
}

// Smooth SDF vector glyph atlas comes directly from FVioFontAtlas::GetDefault() (1024x384 R8)

static std::string FindPrecompiledMetalLibPath() {
    std::error_code ec;
    if (const char* env_dir = std::getenv("OOO_SHADER_DIR"); env_dir && env_dir[0] != '\0') {
        fs::path p = fs::path(env_dir) / "ooo_metal.metallib";
        return fs::is_regular_file(p, ec) ? p.string() : std::string();
    }
    std::vector<fs::path> candidates;
    char exe_buf[4096]{};
    uint32_t exe_sz = sizeof(exe_buf);
    if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
        fs::path exe_p = fs::weakly_canonical(fs::path(exe_buf), ec);
        if (!ec) {
            candidates.push_back(exe_p.parent_path() / "ooo_metal.metallib");
            candidates.push_back(exe_p.parent_path() / "../Shaders/ooo_metal.metallib");
        }
    }
    candidates.push_back(fs::path(ResolveEngineFilePath("build/ooo_metal.metallib")));
    candidates.push_back(fs::path("build/ooo_metal.metallib"));
    for (const auto& p : candidates) {
        if (fs::is_regular_file(p, ec)) return p.string();
    }
    return {};
}

static bool ExpandMetalShaderIncludes(const fs::path& file_path,
                                      bool restrict_to_shader_dir,
                                      std::unordered_set<std::string>& active_stack,
                                      std::string& out_src,
                                      std::string* out_error) {
    std::error_code ec;
    const std::string key = fs::weakly_canonical(file_path, ec).string();
    const std::string guard = key.empty() ? file_path.lexically_normal().string() : key;
    if (!active_stack.insert(guard).second) {
        if (out_error) {
            *out_error = "Cyclic Metal shader include detected at '" + file_path.filename().string() + "'";
        }
        return false;
    }

    std::ifstream f(file_path);
    if (!f) {
        active_stack.erase(guard);
        if (out_error) {
            *out_error = "Could not open Metal shader file '" + file_path.filename().string() +
                         "' at " + file_path.string();
        }
        return false;
    }

    std::ostringstream out;
    std::string line;
    while (std::getline(f, line)) {
        std::string trimmed = line;
        size_t first = trimmed.find_first_not_of(" \t");
        if (first != std::string::npos) trimmed = trimmed.substr(first);
        if (trimmed.rfind("#include", 0) == 0) {
            size_t q1 = trimmed.find('"');
            size_t q2 = (q1 != std::string::npos) ? trimmed.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1) {
                const std::string inc_name = trimmed.substr(q1 + 1, q2 - q1 - 1);
                fs::path inc_path = file_path.parent_path() / inc_name;
                if (!fs::is_regular_file(inc_path, ec) && !restrict_to_shader_dir) {
                    fs::path fallback = ResolveEngineFilePath("src/rhi/metal/shaders/" + inc_name);
                    if (fs::is_regular_file(fallback, ec)) {
                        inc_path = fallback;
                    }
                }
                if (!fs::is_regular_file(inc_path, ec)) {
                    active_stack.erase(guard);
                    if (out_error) {
                        *out_error = "Missing Metal shader include dependency '" + inc_name +
                                     "' required by " + file_path.string() +
                                     " (expected at " + (file_path.parent_path() / inc_name).string() + ")";
                    }
                    return false;
                }
                std::string inc_src;
                if (!ExpandMetalShaderIncludes(inc_path, restrict_to_shader_dir, active_stack, inc_src, out_error)) {
                    active_stack.erase(guard);
                    return false;
                }
                out << inc_src;
                if (!inc_src.empty() && inc_src.back() != '\n') out << '\n';
                continue;
            }
        }
        out << line << '\n';
    }
    active_stack.erase(guard);
    out_src = out.str();
    return true;
}

static std::string LoadMetalShaderSource(std::string* out_error = nullptr) {
    if (out_error) out_error->clear();
    std::error_code ec;
    const char* env_dir = std::getenv("OOO_SHADER_DIR");
    const bool restrict_to_env_dir = (env_dir && env_dir[0] != '\0');
    std::vector<fs::path> candidates;
    if (restrict_to_env_dir) {
        candidates.push_back(fs::path(env_dir) / "ooo_metal.metal");
    } else {
        char exe_buf[4096]{};
        uint32_t exe_sz = sizeof(exe_buf);
        if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
            fs::path exe_p = fs::weakly_canonical(fs::path(exe_buf), ec);
            if (!ec) {
                candidates.push_back(exe_p.parent_path() / "../Shaders/ooo_metal.metal");
                candidates.push_back(exe_p.parent_path() / "Shaders/ooo_metal.metal");
            }
        }
        candidates.push_back(fs::path(ResolveEngineFilePath("src/rhi/metal/shaders/ooo_metal.metal")));
        candidates.push_back(fs::path("src/rhi/metal/shaders/ooo_metal.metal"));
    }

    for (const auto& p : candidates) {
        if (!fs::is_regular_file(p, ec)) continue;
        std::unordered_set<std::string> active_stack;
        std::string expanded;
        if (!ExpandMetalShaderIncludes(p, restrict_to_env_dir, active_stack, expanded, out_error)) {
            return {};
        }
        return expanded;
    }

    if (out_error) {
        std::ostringstream msg;
        msg << "Missing Metal shader source 'ooo_metal.metal' (searched ";
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (i > 0) msg << ", ";
            msg << candidates[i].string();
        }
        msg << ")";
        *out_error = msg.str();
    }
    return {};
}

class MetalRHIDevice final : public IRHIDevice {
public:
    ~MetalRHIDevice() override { Shutdown(); }

    RHIBackendType BackendType() const override { return RHIBackendType::Metal3; }
    std::string DeviceName() const override {
        return device_ ? std::string([[device_ name] UTF8String]) : "Unavailable";
    }

    static GpuRayTracingCapabilities ProbeMetalRtCaps(id<MTLDevice> dev, bool is_paravirtual) {
        GpuRayTracingProbeInput in{};
        in.backend = RHIBackendType::Metal3;
        in.available = (dev != nil);
        in.is_paravirtual = is_paravirtual;
        if (dev) {
            NSString* devName = [dev name];
            in.device_name = devName ? std::string([devName UTF8String]) : std::string("Unknown Metal Device");
            if (@available(macOS 12.0, *)) {
                in.api_supported = [dev supportsRaytracing] ? true : false;
            }
            if (@available(macOS 11.0, *)) {
                in.is_apple_gpu = ([dev supportsFamily:MTLGPUFamilyApple7] ||
                                   [dev supportsFamily:MTLGPUFamilyApple6]) ? true : false;
            }
            if (@available(macOS 14.0, *)) {
                // MTLGPUFamilyApple9 (enum value 1009): first Apple Silicon family with dedicated RT intersector (M3/M4+)
                in.supports_apple9_plus = [dev supportsFamily:static_cast<MTLGPUFamily>(1009)] ? true : false;
                if (in.supports_apple9_plus) in.is_apple_gpu = true;
            }
        }
        return ClassifyRayTracingCapabilities(in);
    }

    GpuDeviceCapabilitySummary GetCapabilitySummary() const override {
        GpuDeviceCapabilitySummary cap{};
        cap.device_name = DeviceName();
        cap.backend_name = (initialized_ && supports_metal3_ && !is_paravirtual_)
            ? "Metal 3"
            : (initialized_ ? "Metal 2 (Feature-Gated)" : "Unavailable");
        cap.available = initialized_ && (device_ != nil);
        cap.is_paravirtual = is_paravirtual_;
        cap.supports_metal3 = supports_metal3_;
        const GpuRayTracingCapabilities rt_cap = GetRayTracingCapabilities();
        cap.supports_raytracing_api = rt_cap.api_supported;
        cap.supports_dedicated_raytracing_hardware = rt_cap.HasDedicatedAcceleration();
        cap.raytracing_acceleration_tier = rt_cap.acceleration_tier;
        cap.raytracing_api_name = rt_cap.api_name;
        cap.raytracing_acceleration_reason = rt_cap.acceleration_reason;
        cap.supports_indirect_draw = SupportsIndirectDraw();
        cap.supports_mesh_shaders = SupportsMeshShaders();
        cap.supports_visibility_buffer = SupportsVisibilityBuffer();
        cap.supports_temporal_upscaler = SupportsTemporalUpscaler();
        cap.supports_binary_archive = (binary_archive_ != nil);
        cap.supports_async_compute = SupportsAsyncCompute();
        return cap;
    }

    bool Initialize(int width, int height, bool headless, void* native_layer) override {
        @autoreleasepool {
            last_init_error_.clear();
            width_ = std::max(1, width);
            height_ = std::max(1, height);
            headless_ = headless;
            is_paravirtual_ = false;
            supports_metal3_ = false;

            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) {
                last_init_error_ = "Metal hardware unavailable: MTLCreateSystemDefaultDevice() returned nil";
                Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Error, last_init_error_);
                return false;
            }
            NSString* devName = [device_ name];
            const bool is_paravirtual = (devName && [devName rangeOfString:@"Paravirtual" options:NSCaseInsensitiveSearch].location != NSNotFound);
            bool supports_metal3 = false;
            if (@available(macOS 13.0, *)) {
                supports_metal3 = [device_ supportsFamily:MTLGPUFamilyMetal3];
            }
            is_paravirtual_ = is_paravirtual;
            supports_metal3_ = supports_metal3;
            const char* allow_pv = std::getenv("OOO_ALLOW_PARAVIRTUAL_METAL");
            if (is_paravirtual && !(allow_pv && allow_pv[0] == '1')) {
                last_init_error_ =
                    "Metal 3 hardware unavailable (Apple Paravirtual VM GPU detected: " +
                    DeviceName() + "); set OOO_ALLOW_PARAVIRTUAL_METAL=1 to force init";
                Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Warning, last_init_error_);
                device_ = nil;
                return false;
            }
            queue_ = [device_ newCommandQueue];
            if (!queue_) {
                last_init_error_ = "Failed to create Metal command queue";
                return false;
            }
            if (!is_paravirtual && supports_metal3) {
                async_compute_queue_ = [device_ newCommandQueue];
                if (@available(macOS 10.14, *)) {
                    async_compute_event_ = [device_ newEvent];
                    gfx_read_done_event_ = [device_ newEvent];
                }
                async_compute_signal_val_ = 0u;
                gfx_read_done_signal_val_ = 0u;
            }

            if (!headless && native_layer) {
                CAMetalLayer* layer = (__bridge CAMetalLayer*)native_layer;
                layer.device = device_;
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                // Issue #67: framebufferOnly = YES enables lossless Apple Silicon TBDR compression
                layer.framebufferOnly = YES;
                layer.drawableSize = CGSizeMake(width_, height_);
            }

            // Issue #67: Triple-buffered async pipelining semaphore (kMaxFramesInFlight = 3)
            in_flight_sem_ = dispatch_semaphore_create(kMaxFramesInFlight);
            frame_ring_idx_ = 0u;
            submitted_frame_seq_ = 0u;
            completed_frame_seq_.store(0u, std::memory_order_relaxed);

            // Issue #65/#112: Probe hardware GPU timestamp counter set & baseline paired CPU/GPU clocks
            timestamp_counter_set_ = nil;
            supports_stage_timestamps_ = false;
            gpu_timestamp_counters_enabled_ = true;
            explicit_gpu_profiling_ = false;
            init_cal_cpu0_ = 0u;
            init_cal_gpu0_ = 0u;
            cached_cal_cpu0_ = 0u;
            cached_cal_cpu1_ = 0u;
            cached_cal_gpu0_ = 0u;
            cached_cal_gpu1_ = 0u;
            has_clock_calibration_ = false;
            last_clock_cal_time_s_ = 0.0;
            last_resolved_timing_seq_ = 0u;
            last_frame_timing_summary_ = GpuFrameTimingSummary{};
            if (@available(macOS 10.15, *)) {
                MTLTimestamp c0 = 0, g0 = 0;
                [device_ sampleTimestamps:&c0 gpuTimestamp:&g0];
                init_cal_cpu0_ = static_cast<uint64_t>(c0);
                init_cal_gpu0_ = static_cast<uint64_t>(g0);
            }
            if (@available(macOS 11.0, *)) {
                if ([device_ supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
                    for (id<MTLCounterSet> cs in [device_ counterSets]) {
                        if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                            timestamp_counter_set_ = cs;
                            supports_stage_timestamps_ = true;
                            break;
                        }
                    }
                }
            }

            // Initialize persistent disk MTLBinaryArchive PSO cache
            // Separate _val archive path when MTL_SHADER_VALIDATION=1 avoids mixing validated/non-validated blobs
            if (shader_cache_path_.empty()) shader_cache_path_ = DefaultShaderCachePath();
            if (!is_paravirtual && supports_metal3) {
                if (@available(macOS 11.0, *)) {
                    MTLBinaryArchiveDescriptor* bad = [[MTLBinaryArchiveDescriptor alloc] init];
                    std::error_code ec;
                    if (fs::is_regular_file(shader_cache_path_, ec)) {
                        bad.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:shader_cache_path_.c_str()]];
                        NSError* baErr = nil;
                        binary_archive_ = [device_ newBinaryArchiveWithDescriptor:bad error:&baErr];
                        if (binary_archive_) {
                            last_shader_cache_hit_ = true;
                        } else {
                            bad.url = nil;
                            binary_archive_ = [device_ newBinaryArchiveWithDescriptor:bad error:&baErr];
                        }
                    } else {
                        NSError* baErr = nil;
                        binary_archive_ = [device_ newBinaryArchiveWithDescriptor:bad error:&baErr];
                    }
                }
            }

            if (!BuildCoreShaderPipelines(true)) return false;

            exposure_hist_buf_ = [device_ newBufferWithLength:64u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            if (exposure_hist_buf_) std::memset([exposure_hist_buf_ contents], 0, 64u * sizeof(uint32_t));
            exposure_state_buf_ = [device_ newBufferWithLength:4u * sizeof(float) options:MTLResourceStorageModeShared];
            if (exposure_state_buf_) {
                float init_exp[4] = {1.0f, 0.26f, 1.0f, 0.0f};
                std::memcpy([exposure_state_buf_ contents], init_exp, sizeof(init_exp));
            }
            for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
                frame_slots_[s].frame_cb_buf = [device_ newBufferWithLength:sizeof(GpuFrameConstants) options:MTLResourceStorageModeShared];
                if (!frame_slots_[s].frame_cb_buf) return false;
                if (@available(macOS 11.0, *)) {
                    if (supports_stage_timestamps_ && timestamp_counter_set_) {
                        MTLCounterSampleBufferDescriptor* csbd = [[MTLCounterSampleBufferDescriptor alloc] init];
                        csbd.counterSet = timestamp_counter_set_;
                        csbd.storageMode = MTLStorageModeShared;
                        csbd.sampleCount = kMaxCounterSamples;
                        NSError* csErr = nil;
                        frame_slots_[s].counter_buf = [device_ newCounterSampleBufferWithDescriptor:csbd error:&csErr];
                    }
                }
            }
            frame_cb_buf_ = frame_slots_[0].frame_cb_buf;

            // Clustered Forward+ light buffers (up to 1024 dynamic lights, 16x9x24 = 3456 clusters)
            clustered_lights_buf_ = [device_ newBufferWithLength:1024u * sizeof(GpuClusteredLight) options:MTLResourceStorageModeShared];
            restir_lights_buf_    = [device_ newBufferWithLength:1024u * sizeof(GpuClusteredLight) options:MTLResourceStorageModeShared];
            cluster_grid_buf_ = [device_ newBufferWithLength:3456u * 2u * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
            cluster_indices_buf_ = [device_ newBufferWithLength:3456u * 32u * sizeof(uint32_t) options:MTLResourceStorageModePrivate];

            // GPU-Driven Indirect Command Buffer (up to 16384 GPU-culled indirect draws)
            {
                if (!is_paravirtual && supports_metal3) {
                    MTLIndirectCommandBufferDescriptor* icbd = [[MTLIndirectCommandBufferDescriptor alloc] init];
                    icbd.commandTypes = MTLIndirectCommandTypeDrawIndexed;
                    icbd.inheritBuffers = NO;
                    icbd.inheritPipelineState = YES;
                    icbd.maxVertexBufferBindCount = 4;
                    icbd.maxFragmentBufferBindCount = 4;
                    indirect_cmd_buf_ = [device_ newIndirectCommandBufferWithDescriptor:icbd
                                                                        maxCommandCount:16384
                                                                                options:MTLResourceStorageModePrivate];
                    indirect_cmd_buf_phase2_ = [device_ newIndirectCommandBufferWithDescriptor:icbd
                                                                               maxCommandCount:16384
                                                                                       options:MTLResourceStorageModePrivate];
                }
                indirect_vis_cnt_buf_ = [device_ newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                rvt_feedback_buf_ = [device_ newBufferWithLength:256u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                if (rvt_feedback_buf_) std::memset([rvt_feedback_buf_ contents], 0, 256u * sizeof(uint32_t));
            }

            // Physically-Based HDR Sky Cubemap IBL (64x64x6 RGBA16Float, 5 mips) + cached views (#73) + 64x64 RG16Float GGX BRDF LUT
            {
                MTLTextureDescriptor* cd = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                                 size:64
                                                                                            mipmapped:YES];
                cd.mipmapLevelCount = 5;
                cd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
                cd.storageMode = MTLStorageModePrivate;
                sky_ibl_cubemap_ = [device_ newTextureWithDescriptor:cd];
                if (sky_ibl_cubemap_) {
                    sky_ibl_mip0_cube_view_ = [sky_ibl_cubemap_ newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                  textureType:MTLTextureTypeCube
                                                                                       levels:NSMakeRange(0, 1)
                                                                                       slices:NSMakeRange(0, 6)];
                    for (NSUInteger mip = 0; mip < 5; ++mip) {
                        sky_ibl_mip_views_[mip] = [sky_ibl_cubemap_ newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                      textureType:MTLTextureType2DArray
                                                                                           levels:NSMakeRange(mip, 1)
                                                                                           slices:NSMakeRange(0, 6)];
                    }
                }
                allocated_gpu_bytes_ += 262144ULL;

                MTLTextureDescriptor* bd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                                                              width:64
                                                                                             height:64
                                                                                          mipmapped:NO];
                bd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                bd.storageMode = MTLStorageModePrivate;
                brdf_lut_tex_ = [device_ newTextureWithDescriptor:bd];
                allocated_gpu_bytes_ += 64ULL * 64ULL * 4ULL;
                brdf_lut_baked_ = false;
                sky_ibl_valid_ = false;
                sky_ibl_frame_ = 0;

                // Phase 2: Precomputed Hillaire 2020 Sky Atmosphere LUT stack (256x64 Transmittance, 32x32 MultiScatter, 32x32x32 Aerial)
                {
                    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                                  width:256
                                                                                                 height:64
                                                                                              mipmapped:NO];
                    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    td.storageMode = MTLStorageModePrivate;
                    sky_trans_lut_tex_ = [device_ newTextureWithDescriptor:td];
                    allocated_gpu_bytes_ += 256ULL * 64ULL * 8ULL;

                    MTLTextureDescriptor* md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                                  width:32
                                                                                                 height:32
                                                                                              mipmapped:NO];
                    md.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    md.storageMode = MTLStorageModePrivate;
                    sky_ms_lut_tex_ = [device_ newTextureWithDescriptor:md];
                    allocated_gpu_bytes_ += 32ULL * 32ULL * 8ULL;

                    MTLTextureDescriptor* ad = [[MTLTextureDescriptor alloc] init];
                    ad.textureType = MTLTextureType3D;
                    ad.pixelFormat = MTLPixelFormatRGBA16Float;
                    ad.width = 32;
                    ad.height = 32;
                    ad.depth = 32;
                    ad.mipmapLevelCount = 1;
                    ad.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    ad.storageMode = MTLStorageModePrivate;
                    sky_aerial_lut_tex_ = [device_ newTextureWithDescriptor:ad];
                    allocated_gpu_bytes_ += 32ULL * 32ULL * 32ULL * 8ULL;
                    sky_atmo_static_luts_baked_ = false;
                    sky_aerial_lut_valid_ = false;
                }

                MTLTextureDescriptor* dcd = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                                  size:1
                                                                                             mipmapped:NO];
                dcd.usage = MTLTextureUsageShaderRead;
                dcd.storageMode = MTLStorageModeShared;
                dummy_sky_cubemap_ = [device_ newTextureWithDescriptor:dcd];
                if (dummy_sky_cubemap_) {
                    const uint16_t one_half[4] = {0x3C00u, 0x3C00u, 0x3C00u, 0x3C00u}; // (1,1,1,1) fp16
                    for (NSUInteger sl = 0; sl < 6; ++sl) {
                        [dummy_sky_cubemap_ replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                                              mipmapLevel:0
                                                    slice:sl
                                                withBytes:one_half
                                              bytesPerRow:sizeof(one_half)
                                            bytesPerImage:sizeof(one_half)];
                    }
                }
            }

            // Issue #72: 3D Froxel Volumetric Fog textures are lazily allocated on first use; allocate tiny 1x1x1 dummy now
            {
                MTLTextureDescriptor* dfd = [[MTLTextureDescriptor alloc] init];
                dfd.textureType = MTLTextureType3D;
                dfd.pixelFormat = MTLPixelFormatRGBA8Unorm;
                dfd.width = 1; dfd.height = 1; dfd.depth = 1;
                dfd.mipmapLevelCount = 1;
                dfd.usage = MTLTextureUsageShaderRead;
                dfd.storageMode = MTLStorageModeShared;
                dummy_froxel_tex_ = [device_ newTextureWithDescriptor:dfd];
                uint8_t id_fog[4] = {0, 0, 0, 255};
                [dummy_froxel_tex_ replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1)
                                     mipmapLevel:0 slice:0 withBytes:id_fog bytesPerRow:4 bytesPerImage:4];
            }

            // Unit cube vertex buffer for Deferred Decals (36 float3 vertices)
            {
                static const float kCubeVerts[36][3] = {
                    {-1,-1,-1},{ 1,-1,-1},{ 1, 1,-1}, {-1,-1,-1},{ 1, 1,-1},{-1, 1,-1},
                    {-1,-1, 1},{ 1, 1, 1},{ 1,-1, 1}, {-1,-1, 1},{-1, 1, 1},{ 1, 1, 1},
                    {-1,-1,-1},{-1, 1,-1},{-1, 1, 1}, {-1,-1,-1},{-1, 1, 1},{-1,-1, 1},
                    { 1,-1,-1},{ 1, 1, 1},{ 1, 1,-1}, { 1,-1,-1},{ 1,-1, 1},{ 1, 1, 1},
                    {-1,-1,-1},{-1,-1, 1},{ 1,-1, 1}, {-1,-1,-1},{ 1,-1, 1},{ 1,-1,-1},
                    {-1, 1,-1},{ 1, 1, 1},{-1, 1, 1}, {-1, 1,-1},{ 1, 1,-1},{ 1, 1, 1},
                };
                decal_cube_buf_ = [device_ newBufferWithBytes:kCubeVerts length:sizeof(kCubeVerts) options:MTLResourceStorageModeShared];
            }

            // Shadow depth-only PSOs already built inside BuildCoreShaderPipelines()
            if (!shadow_pso_ || !local_shadow_pso_ || !shadow_masked_pso_ || !local_shadow_masked_pso_ ||
                !point_shadow_pso_ || !point_shadow_masked_pso_) return false;

            // Default point shadow uniforms (disabled until UploadPointShadowInfo is called)
            point_shadow_info_ = GpuPointShadowInfo{};
            point_shadow_info_.near_far_cnt[0] = 10.f;
            point_shadow_info_.near_far_cnt[1] = 0.002f;
            point_shadow_info_.near_far_cnt[2] = 0.f;
            for (int i = 0; i < 16; ++i) point_shadow_info_.light_to_slot[i] = -1;
            surface_cache_u_ = SurfaceCacheGpuUniformsGpu{};
            surface_cache_u_.bounds_max[3] = 0.85f;

            // 2048x2048x3 3-Cascade Directional Shadow Map Depth2DArray (near 30m, mid 120m, far 450m)
            {
                MTLTextureDescriptor* smd = [[MTLTextureDescriptor alloc] init];
                smd.textureType = MTLTextureType2DArray;
                smd.pixelFormat = MTLPixelFormatDepth32Float;
                smd.width = 2048;
                smd.height = 2048;
                smd.arrayLength = 3;
                smd.mipmapLevelCount = 1;
                smd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                smd.storageMode = MTLStorageModePrivate;
                shadow_depth_tex_ = [device_ newTextureWithDescriptor:smd];
                allocated_gpu_bytes_ += 2048ULL * 2048ULL * 4ULL * 3ULL;
            }

            // 512x512x4 Local Spot Light Shadow Map Depth2DArray
            {
                MTLTextureDescriptor* lsmd = [[MTLTextureDescriptor alloc] init];
                lsmd.textureType = MTLTextureType2DArray;
                lsmd.pixelFormat = MTLPixelFormatDepth32Float;
                lsmd.width = 512;
                lsmd.height = 512;
                lsmd.arrayLength = 4;
                lsmd.mipmapLevelCount = 1;
                lsmd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                lsmd.storageMode = MTLStorageModePrivate;
                local_shadow_depth_tex_ = [device_ newTextureWithDescriptor:lsmd];
                allocated_gpu_bytes_ += 512ULL * 512ULL * 4ULL * 4ULL;
            }

            // Depth states
            MTLDepthStencilDescriptor* dsdOpaque = [[MTLDepthStencilDescriptor alloc] init];
            dsdOpaque.depthCompareFunction = MTLCompareFunctionLessEqual;
            dsdOpaque.depthWriteEnabled = YES;
            depth_opaque_ = [device_ newDepthStencilStateWithDescriptor:dsdOpaque];

            MTLDepthStencilDescriptor* dsdReadOnly = [[MTLDepthStencilDescriptor alloc] init];
            dsdReadOnly.depthCompareFunction = MTLCompareFunctionLessEqual;
            dsdReadOnly.depthWriteEnabled = NO;
            depth_readonly_ = [device_ newDepthStencilStateWithDescriptor:dsdReadOnly];

            MTLDepthStencilDescriptor* dsdNone = [[MTLDepthStencilDescriptor alloc] init];
            dsdNone.depthCompareFunction = MTLCompareFunctionAlways;
            dsdNone.depthWriteEnabled = NO;
            depth_none_ = [device_ newDepthStencilStateWithDescriptor:dsdNone];

            MTLDepthStencilDescriptor* dsdAlwaysWrite = [[MTLDepthStencilDescriptor alloc] init];
            dsdAlwaysWrite.depthCompareFunction = MTLCompareFunctionAlways;
            dsdAlwaysWrite.depthWriteEnabled = YES;
            depth_always_write_ = [device_ newDepthStencilStateWithDescriptor:dsdAlwaysWrite];

            // Tiny 1x1 dummy VSM atlas + 4-byte dummy page table (0 MB overhead when r.Shadow.Virtual == 0)
            {
                MTLTextureDescriptor* dvtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                                width:1 height:1 mipmapped:NO];
                dvtd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                dvtd.storageMode = MTLStorageModePrivate;
                dummy_vsm_atlas_tex_ = [device_ newTextureWithDescriptor:dvtd];
                uint32_t zero_entry = 0u;
                dummy_vsm_page_table_buf_ = [device_ newBufferWithBytes:&zero_entry
                                                                 length:sizeof(uint32_t)
                                                                options:MTLResourceStorageModeShared];
            }

            // Tiny 1x1x6 dummy DepthCubeArray for point-light shadows (0 MB overhead when 0 shadowed point lights)
            {
                MTLTextureDescriptor* dptd = [[MTLTextureDescriptor alloc] init];
                dptd.textureType = MTLTextureTypeCubeArray;
                dptd.pixelFormat = MTLPixelFormatDepth32Float;
                dptd.width = 1;
                dptd.height = 1;
                dptd.arrayLength = 1;
                dptd.mipmapLevelCount = 1;
                dptd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                dptd.storageMode = MTLStorageModePrivate;
                dummy_point_shadow_cube_tex_ = [device_ newTextureWithDescriptor:dptd];
                if (dummy_point_shadow_cube_tex_) {
                    id<MTLCommandBuffer> initCb = [queue_ commandBuffer];
                    for (uint32_t f = 0; f < 6u; ++f) {
                        MTLRenderPassDescriptor* cpd = [MTLRenderPassDescriptor renderPassDescriptor];
                        cpd.depthAttachment.texture = dummy_point_shadow_cube_tex_;
                        cpd.depthAttachment.slice = f;
                        cpd.depthAttachment.loadAction = MTLLoadActionClear;
                        cpd.depthAttachment.storeAction = MTLStoreActionStore;
                        cpd.depthAttachment.clearDepth = 1.0;
                        id<MTLRenderCommandEncoder> cenc = [initCb renderCommandEncoderWithDescriptor:cpd];
                        [cenc endEncoding];
                    }
                    // Issue #68: Commit asynchronously (GPU executes in-order before first frame)
                    [initCb commit];
                }
            }

            // 1x1x1 dummy 3D Surface-Cache GI probe textures (sh0.w = 1.0 sky_vis, sh1..3 = 0)
            {
                MTLTextureDescriptor* ptd = [[MTLTextureDescriptor alloc] init];
                ptd.textureType = MTLTextureType3D;
                ptd.pixelFormat = MTLPixelFormatRGBA16Float;
                ptd.width = 1; ptd.height = 1; ptd.depth = 1;
                ptd.mipmapLevelCount = 1;
                ptd.usage = MTLTextureUsageShaderRead;
                ptd.storageMode = MTLStorageModeShared;
                dummy_probe_sh0_tex_ = [device_ newTextureWithDescriptor:ptd];
                dummy_probe_sh_zero_tex_ = [device_ newTextureWithDescriptor:ptd];
                const __fp16 sh0_px[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                const __fp16 zero_px[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                [dummy_probe_sh0_tex_ replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1)
                                        mipmapLevel:0 slice:0 withBytes:sh0_px bytesPerRow:8 bytesPerImage:8];
                [dummy_probe_sh_zero_tex_ replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1)
                                            mipmapLevel:0 slice:0 withBytes:zero_px bytesPerRow:8 bytesPerImage:8];
            }

            // 1x1 dummy Runtime Virtual Texture (RVT) RGBA8Uint page table + MPC constant buffer
            {
                MTLTextureDescriptor* rtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Uint
                                                                                               width:1 height:1 mipmapped:NO];
                rtd.usage = MTLTextureUsageShaderRead;
                rtd.storageMode = MTLStorageModeShared;
                dummy_rvt_pt_tex_ = [device_ newTextureWithDescriptor:rtd];
                const uint32_t zero_pt = 0u;
                [dummy_rvt_pt_tex_ replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&zero_pt bytesPerRow:4];
                mpc_uniforms_buf_ = [device_ newBufferWithLength:sizeof(GpuMpcUniforms) options:MTLResourceStorageModeShared];
                if (mpc_uniforms_buf_) std::memset([mpc_uniforms_buf_ contents], 0, sizeof(GpuMpcUniforms));
            }

            // Samplers (Issue #66: removed dead nearest_sampler_)
            MTLSamplerDescriptor* lsd = [[MTLSamplerDescriptor alloc] init];
            lsd.minFilter = MTLSamplerMinMagFilterLinear;
            lsd.magFilter = MTLSamplerMinMagFilterLinear;
            lsd.mipFilter = MTLSamplerMipFilterLinear;
            lsd.maxAnisotropy = 16;
            lsd.sAddressMode = MTLSamplerAddressModeRepeat;
            lsd.tAddressMode = MTLSamplerAddressModeRepeat;
            linear_sampler_ = [device_ newSamplerStateWithDescriptor:lsd];

            MTLSamplerDescriptor* clsd = [[MTLSamplerDescriptor alloc] init];
            clsd.minFilter = MTLSamplerMinMagFilterLinear;
            clsd.magFilter = MTLSamplerMinMagFilterLinear;
            clsd.mipFilter = MTLSamplerMipFilterLinear;
            clsd.sAddressMode = MTLSamplerAddressModeClampToEdge;
            clsd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            clamp_linear_sampler_ = [device_ newSamplerStateWithDescriptor:clsd];

            MTLSamplerDescriptor* cnsd = [[MTLSamplerDescriptor alloc] init];
            cnsd.minFilter = MTLSamplerMinMagFilterNearest;
            cnsd.magFilter = MTLSamplerMinMagFilterNearest;
            cnsd.mipFilter = MTLSamplerMipFilterNearest;
            cnsd.sAddressMode = MTLSamplerAddressModeClampToEdge;
            cnsd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            clamp_nearest_sampler_ = [device_ newSamplerStateWithDescriptor:cnsd];

            // Default 1x1 white texture
            uint8_t white[4] = {255, 255, 255, 255};
            MTLTextureDescriptor* wtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                           width:1 height:1 mipmapped:NO];
            white_tex_ = [device_ newTextureWithDescriptor:wtd];
            [white_tex_ replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:white bytesPerRow:4];

            // Default 1x1x1 dummy 3D SDF texture (+10000 cm open space, R16Float for #72)
            {
                MTLTextureDescriptor* sd3 = [[MTLTextureDescriptor alloc] init];
                sd3.textureType = MTLTextureType3D;
                sd3.pixelFormat = MTLPixelFormatR16Float;
                sd3.width = 1; sd3.height = 1; sd3.depth = 1;
                sd3.mipmapLevelCount = 1;
                sd3.usage = MTLTextureUsageShaderRead;
                sd3.storageMode = MTLStorageModeShared;
                dummy_sdf_tex_ = [device_ newTextureWithDescriptor:sd3];
                const __fp16 open_d = static_cast<__fp16>(10000.0f);
                [dummy_sdf_tex_ replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1)
                                  mipmapLevel:0 slice:0
                                    withBytes:&open_d bytesPerRow:sizeof(__fp16) bytesPerImage:sizeof(__fp16)];
            }

            // Smooth SDF Font Atlas R8 texture (1024x384 TrueType/Vector SDF)
            const auto& sdf_font = FVioFontAtlas::GetDefault();
            const int fw = sdf_font.Width();
            const int fh = sdf_font.Height();
            MTLTextureDescriptor* ftd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                           width:static_cast<NSUInteger>(fw)
                                                                                          height:static_cast<NSUInteger>(fh)
                                                                                       mipmapped:NO];
            font_tex_ = [device_ newTextureWithDescriptor:ftd];
            [font_tex_ replaceRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(fw), static_cast<NSUInteger>(fh))
                         mipmapLevel:0 withBytes:sdf_font.PixelsR8().data() bytesPerRow:static_cast<NSUInteger>(fw)];
            allocated_gpu_bytes_ += static_cast<uint64_t>(fw) * static_cast<uint64_t>(fh);

            CreateTargets(width_, height_);
            initialized_ = true;
            Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Display,
                                     "Metal 3 RHI initialized on " + DeviceName() +
                                     " (" + std::to_string(width_) + "x" + std::to_string(height_) + ")");
            return true;
        }
    }

    void Resize(int width, int height) override {
        width = std::max(1, width);
        height = std::max(1, height);
        if (width == width_ && height == height_) return;
        width_ = width;
        height_ = height;
        if (initialized_) {
            @autoreleasepool {
                DrainInFlightFrames();
                CreateTargets(width_, height_);
            }
        }
    }

    void Shutdown() override {
        @autoreleasepool {
            FlushPendingUploads(true);
            DrainInFlightFrames();
            DiscardAllAsyncFrameCaptures();
            if (sync_readback_buf_bytes_ > 0u && allocated_gpu_bytes_ >= sync_readback_buf_bytes_) {
                allocated_gpu_bytes_ -= sync_readback_buf_bytes_;
            }
            sync_readback_buf_ = nil;
            sync_readback_buf_bytes_ = 0u;
            readback_bgra_scratch_.clear();
            readback_bgra_scratch_.shrink_to_fit();
            FlushShaderCache();
            mesh_cache_.clear();
            skin_asset_cache_.clear();
            meshlet_cache_.clear();
            texture_cache_.clear();
            texture_gpu_bytes_.clear();
            deferred_release_textures_.clear();
            pending_upload_tex_keepalive_.clear();
            srgb_textures_.clear();
            custom_material_psos_.clear();
            custom_pso_by_src_hash_.clear();
            custom_material_indirect_psos_.clear();
            custom_indirect_pso_by_src_hash_.clear();
            custom_meshlet_psos_.clear();
            custom_meshlet_pso_by_src_hash_.clear();
            persistent_scene_slots_.clear();
            rvt_page_table_tex_ = nil;
            rvt_physical_atlas_tex_ = nil;
            dummy_rvt_pt_tex_ = nil;
            mpc_uniforms_buf_ = nil;
            last_pass_timings_.clear();
            last_frame_timing_summary_ = GpuFrameTimingSummary{};
            last_resolved_timing_seq_ = 0u;
            init_cal_cpu0_ = 0u;
            init_cal_gpu0_ = 0u;
            cached_cal_cpu0_ = 0u;
            cached_cal_cpu1_ = 0u;
            cached_cal_gpu0_ = 0u;
            cached_cal_gpu1_ = 0u;
            has_clock_calibration_ = false;
            last_clock_cal_time_s_ = 0.0;
            for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
                frame_slots_[s] = FrameRingSlot{};
            }
            last_submitted_cb_ = nil;
            last_async_cb_ = nil;
            async_compute_queue_ = nil;
            async_compute_event_ = nil;
            gfx_read_done_event_ = nil;
            async_compute_signal_val_ = 0u;
            gfx_read_done_signal_val_ = 0u;
            in_flight_sem_ = nil;
            timestamp_counter_set_ = nil;
            supports_stage_timestamps_ = false;
            decal_cube_buf_ = nil;
            exposure_hist_buf_ = nil;
            exposure_state_buf_ = nil;
            gi_probes_buf_ = nil;
            clustered_lights_buf_ = nil;
            restir_lights_buf_ = nil;
            restir_light_count_ = 0u;
            restir_lights_explicit_ = false;
            cluster_grid_buf_ = nil;
            cluster_indices_buf_ = nil;
            indirect_cmd_buf_ = nil;
            indirect_cmd_buf_phase2_ = nil;
            indirect_encode_arg_buf_ = nil;
            indirect_encode_arg_buf_phase2_ = nil;
            indirect_vis_cnt_buf_ = nil;
            pbr_indirect_opaque_pso_ = nil;
            pbr_indirect_masked_pso_ = nil;
            indirect_encode_pbr_pso_ = nil;
            indirect_encode_pbr_phase2_pso_ = nil;
            rvt_feedback_buf_ = nil;
            rvt_feedback_pso_ = nil;
            meshlet_object_fn_ = nil;
            meshlet_mesh_fn_ = nil;
            particle_sim_buf_ = nil;
            sparse_gi_gather_pso_ = nil;
            sparse_gi_bilateral_pso_ = nil;
            sparse_brick_table_buf_ = nil;
            sparse_brick_atlas_tex_ = nil;
            sparse_probes_buf_ = nil;
            sparse_probe_hash_buf_ = nil;
            sparse_gi_raw_tex_ = nil;
            visbuf_build_tasks_pso_ = nil;
            visbuf_clear_pso_ = nil;
            visbuf_sw_raster_pso_ = nil;
            visbuf_classify_pso_ = nil;
            visbuf_shade_pso_ = nil;
            visbuf_hw_pso_ = nil;
            visbuf_depth_resolve_pso_ = nil;
            visbuf_hw_icb_ = nil;
            visbuf_hw_icb_arg_buf_ = nil;
            visbuf_hw_id_tex_ = nil;
            visbuf_resolved_depth_tex_ = nil;
            visbuf_sw_vis64_buf_ = nil;
            visbuf_tile_masks_buf_ = nil;
            visbuf_active_tiles_buf_ = nil;
            visbuf_pool_verts_buf_ = nil;
            visbuf_pool_meshlets_buf_ = nil;
            visbuf_pool_mverts_buf_ = nil;
            visbuf_pool_mtris_buf_ = nil;
            visbuf_pool_verts_count_ = 0u;
            visbuf_pool_meshlets_count_ = 0u;
            visbuf_pool_mverts_count_ = 0u;
            visbuf_pool_mtris_count_ = 0u;
            visbuf_pool_stale_erases_ = 0u;
            visbuf_pool_compactions_ = 0u;
            visbuf_pool_map_.clear();
            gpu_scene_buf_ = nil;
            gpu_scene_ring_buf_ = nil;
            gpu_scene_ring_head_ = 0u;
            gpu_scene_capacity_ = 0u;
            gpu_scene_stats_ = GpuSceneRingStats{};
            cloth_predict_pso_ = nil;
            cloth_solve_pso_ = nil;
            cloth_apply_pso_ = nil;
            groom_hair_sim_pso_ = nil;
            gbuffer_contact_sheet_pso_ = nil;
            cloth_particles_buf_ = nil;
            cloth_constraints_buf_ = nil;
            cloth_corr_buf_ = nil;
            hair_rest_buf_ = nil;
            hair_points_buf_ = nil;
            if (last_sim_cb_) {
                [last_sim_cb_ waitUntilCompleted];
                last_sim_cb_ = nil;
            }
            ReapCompletedRtRefitCbs(true);
            last_blas_refit_op_count_ = 0u;
            last_blas_refit_batch_count_ = 0u;
            last_blas_refit_overlap_count_ = 0u;
            last_blas_refit_scratch_bytes_ = 0u;
            rt_refit_completed_cb_count_ = 0u;
            rt_refit_error_cb_count_ = 0u;
            rt_refit_scratch_cap_override_ = 0u;
            for (const auto& [rid, rc] : resident_cloths_) {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, rc.gpu_bytes);
            }
            resident_cloths_.clear();
            for (const auto& [rid, rg] : resident_grooms_) {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, rg.gpu_bytes);
            }
            resident_grooms_.clear();
            {
                std::lock_guard<std::mutex> lk(sim_diag_mutex_);
                sim_diag_ = GpuClothHairSimDiagnostics{};
            }
            contact_sheet_tex_ = nil;
            ocean_wave_buf_ = nil;
            for (int b = 0; b < 2; ++b) {
                ocean_fft_h_buf_[b] = nil;
                ocean_fft_dx_buf_[b] = nil;
                ocean_fft_dy_buf_[b] = nil;
            }
            ocean_fft_out_buf_ = nil;
            ocean_fft_alloc_n_ = 0u;
            vsm_page_req_buf_ = nil;
            dummy_vsm_page_table_buf_ = nil;
            vsm_atlas_tex_ = nil;
            dummy_vsm_atlas_tex_ = nil;
            vsm_atlas_initialized_ = false;
            vsm_gpu_bytes_ = 0;
            vsm_frame_counter_ = 0;
            vsm_req_scratch_.clear();
            vsm_dirty_pages_.clear();
            vsm_caster_cache_.clear();
            rt_tlas_ = nil;
            rt_instance_meta_buf_ = nil;
            rt_instance_geom_buf_ = nil;
            rt_bindless_resources_.clear();
            rt_tlas_has_masked_ = false;
            rt_instance_meta_count_ = 0u;
            rt_scratch_buf_ = nil;
            rt_tlas_gpu_bytes_ = 0;
            rt_blas_gpu_bytes_.clear();
            rt_blas_tri_counts_.clear();
            rt_submesh_blas_cache_.clear();
            rt_submesh_blas_gpu_bytes_.clear();
            frame_cb_buf_ = nil;
            shadow_depth_tex_ = nil;
            local_shadow_depth_tex_ = nil;
            point_shadow_cube_tex_ = nil;
            dummy_point_shadow_cube_tex_ = nil;
            csm_cache_valid_[0] = csm_cache_valid_[1] = csm_cache_valid_[2] = false;
            csm_cache_sig_[0] = csm_cache_sig_[1] = csm_cache_sig_[2] = 0;
            csm_small_cache_sig_[0] = csm_small_cache_sig_[1] = csm_small_cache_sig_[2] = 0;
            for (int ps = 0; ps < 4; ++ps) {
                point_shadow_slot_valid_[ps] = false;
                point_shadow_slot_sig_[ps] = 0;
            }
            point_shadow_gpu_bytes_ = 0;
            for (int b = 0; b < 4; ++b) probe_sh_tex_[b] = nil;
            dummy_probe_sh0_tex_ = nil;
            dummy_probe_sh_zero_tex_ = nil;
            probe_sh_gpu_bytes_ = 0;
            probe_sh_dims_[0] = probe_sh_dims_[1] = probe_sh_dims_[2] = 0;
            surface_cache_u_ = SurfaceCacheGpuUniformsGpu{};
            point_shadow_info_ = GpuPointShadowInfo{};
            for (int i = 0; i < 16; ++i) point_shadow_info_.light_to_slot[i] = -1;
            rt_blas_cache_.clear();
            offscreen_color_ = nil;
            depth_tex_ = nil;
            scene_color_copy_tex_ = nil;
            scene_depth_copy_tex_ = nil;
            hiz_tex_ = nil;
            hiz_mip_views_.clear();
            global_sdf_tex_ = nil;
            dummy_sdf_tex_ = nil;
            froxel_scatter_tex_ = nil;
            froxel_accum_tex_ = nil;
            dummy_froxel_tex_ = nil;
            rt_out_tex_ = nil;
            dummy_write_tex_ = nil;
            rt_refl_ao_raw_tex_ = nil;
            rt_refl_ao_hist_[0] = nil;
            rt_refl_ao_hist_[1] = nil;
            rt_refl_ao_idx_ = 0;
            rt_refl_ao_initialized_ = false;
            rt_refl_ao_target_gpu_bytes_ = 0u;
            rt_target_gpu_bytes_ = 0u;
            rt_sun_shadow_raw_tex_ = nil;
            rt_sun_shadow_hist_[0] = nil; rt_sun_shadow_hist_[1] = nil;
            rt_sun_shadow_idx_ = 0u;
            rt_sun_shadow_initialized_ = false;
            rt_restir_di_res_[0] = nil; rt_restir_di_res_[1] = nil;
            rt_restir_di_raw_tex_ = nil;
            rt_restir_di_hist_[0] = nil; rt_restir_di_hist_[1] = nil;
            rt_restir_di_idx_ = 0u;
            rt_restir_di_initialized_ = false;
            rt_direct_target_gpu_bytes_ = 0u;
            last_rt_pass_enabled_ = false;
            last_rt_internal_w_ = 0u;
            last_rt_internal_h_ = 0u;
            rt_restir_init_rad_ = nil;
            rt_restir_init_meta_ = nil;
            rt_restir_rad_[0] = nil;
            rt_restir_rad_[1] = nil;
            rt_restir_meta_[0] = nil;
            rt_restir_meta_[1] = nil;
            rt_restir_initialized_ = false;
            rt_restir_idx_ = 0;
            rt_hist_tex_[0] = nil;
            rt_hist_tex_[1] = nil;
            rt_moments_tex_[0] = nil;
            rt_moments_tex_[1] = nil;
            rt_denoise_tex_[0] = nil;
            rt_denoise_tex_[1] = nil;
            rt_prev_depth_tex_ = nil;
            rt_prev_normal_tex_ = nil;
            rt_svgf_initialized_ = false;
            rt_svgf_hist_idx_ = 0;
            rt_frame_counter_ = 0;
            dedup_static_cache_.clear();
            dedup_skin_cache_.clear();
            motion_vec_tex_ = nil;
            reactive_mask_tex_ = nil;
            object_vel_tex_ = nil;
            actor_id_tex_ = nil;
            hdr_cloud_tmp_tex_ = nil;
            cloud_noise_3d_tex_ = nil;
            cloud_noise_3d_baked_ = false;
            fluid_vol_tex_ = nil;
            fluid_vel_tex_[0] = nil; fluid_vel_tex_[1] = nil;
            fluid_scalar_tex_[0] = nil; fluid_scalar_tex_[1] = nil;
            fluid_curl_tex_ = nil;
            fluid_div_tex_ = nil;
            fluid_press_tex_[0] = nil; fluid_press_tex_[1] = nil;
            upscaled_hdr_tex_ = nil;
            metalfx_scaler_ = nil;
            hdr_color_tex_ = nil;
            normal_rough_tex_ = nil;
            rt_recv_tex_ = nil;
            sun_direct_tex_ = nil;
            hdr_lit_tex_ = nil;
            taa_hist_tex_[0] = nil;
            taa_hist_tex_[1] = nil;
            gtao_tex_ = nil;
            gtao_blur_tex_ = nil;
            for (int i = 0; i < 3; ++i) bloom_down_tex_[i] = nil;
            for (int i = 0; i < 2; ++i) bloom_up_tex_[i] = nil;
            transient_heap_ = nil;
            transient_fence_ = nil;
            white_tex_ = nil;
            font_tex_ = nil;
            sky_ibl_cubemap_ = nil;
            dummy_sky_cubemap_ = nil;
            sky_ibl_mip0_cube_view_ = nil;
            for (int m = 0; m < 5; ++m) sky_ibl_mip_views_[m] = nil;
            brdf_lut_tex_ = nil;
            brdf_lut_baked_ = false;
            sky_trans_lut_tex_ = nil;
            sky_ms_lut_tex_ = nil;
            sky_aerial_lut_tex_ = nil;
            sky_atmo_static_luts_baked_ = false;
            sky_aerial_lut_valid_ = false;
            sky_trans_lut_pso_ = nil;
            sky_ms_lut_pso_ = nil;
            sky_aerial_lut_pso_ = nil;
            sky_ibl_valid_ = false;
            sky_ibl_frame_ = 0;
            brdf_lut_pso_ = nil;
            sky_ibl_bake_pso_ = nil;
            sky_ibl_prefilter_pso_ = nil;
            skin_pso_ = nil;
            meshlet_cull_compact_pso_ = nil;
            auto_exposure_hist_pso_ = nil;
            auto_exposure_adapt_pso_ = nil;
            sdf_gi_probe_pso_ = nil;
            hiz_mip0_pso_ = nil;
            hiz_down_pso_ = nil;
            clustered_light_cull_pso_ = nil;
            indirect_cull_pso_ = nil;
            motion_vec_pso_ = nil;
            froxel_inject_pso_ = nil;
            froxel_integrate_pso_ = nil;
            rt_trace_pso_ = nil;
            rt_multi_bounce_pso_ = nil;
            rt_diffuse_gi_pso_ = nil;
            rt_refl_ao_pso_ = nil;
            rt_refl_ao_denoise_pso_ = nil;
            rt_soft_sun_shadow_pso_ = nil;
            rt_soft_sun_shadow_denoise_pso_ = nil;
            rt_restir_di_temporal_pso_ = nil;
            rt_restir_di_spatial_shade_pso_ = nil;
            rt_restir_di_denoise_pso_ = nil;
            rt_direct_resolve_pso_ = nil;
            rt_diag_trace_pso_ = nil;
            rt_diag_multi_bounce_pso_ = nil;
            rt_diag_library_ = nil;
            rt_diag_enabled_ = false;
            rt_dispatch_limits_ = GpuRtDispatchLimits{};
            rt_dispatch_limits_explicit_ = false;
            for (uint32_t fi = 0u; fi < kMaxFramesInFlight; ++fi) {
                frame_slots_[fi].rt_diag_counts_buf = nil;
            }
            rt_restir_temporal_pso_ = nil;
            rt_restir_spatial_pso_ = nil;
            rt_svgf_temporal_pso_ = nil;
            rt_svgf_atrous_pso_ = nil;
            rt_copy_gbuf_pso_ = nil;
            vsm_mark_pso_ = nil;
            vsm_page_pso_ = nil;
            vsm_page_instanced_pso_ = nil;
            vsm_clear_tile_pso_ = nil;
            particle_sim_pso_ = nil;
            cloud_noise_3d_pso_ = nil;
            ocean_wave_compute_pso_ = nil;
            fluid3d_inject_pso_ = nil;
            fluid3d_advect_pso_ = nil;
            fluid3d_div_pso_ = nil;
            fluid3d_jacobi_pso_ = nil;
            fluid3d_project_pso_ = nil;
            ocean_fft_spec_pso_ = nil;
            ocean_fft_tg_1d_pso_ = nil;
            ocean_fft_pass_pso_ = nil;
            ocean_fft_final_pso_ = nil;
            volumetric_clouds_3d_pso_ = nil;
            fluid3d_raymarch_pso_ = nil;
            object_vel_pick_pso_ = nil;
            object_vel_pick_instanced_pso_ = nil;
            meshlet_pbr_pso_ = nil;
            meshlet_pbr_masked_pso_ = nil;
            depth_opaque_ = nil;
            depth_readonly_ = nil;
            depth_none_ = nil;
            depth_always_write_ = nil;
            binary_archive_ = nil;
            binary_archive_dirty_ = false;
            is_paravirtual_ = false;
            supports_metal3_ = false;
            clustered_light_count_ = 0;
            has_global_sdf_ = false;
            hiz_valid_ = false;
            hiz_mip_count_ = 1;
            {
                std::lock_guard<std::mutex> lk(stats_mutex_);
                completed_gpu_frames_.clear();
                last_frame_gpu_ms_ = 0.0;
                last_rt_diag_counts_ = GpuRtDiagnosticQueryCounts{};
            }
            sky_pso_ = nil;
            shadow_pso_ = nil;
            shadow_instanced_pso_ = nil;
            shadow_masked_pso_ = nil;
            shadow_masked_instanced_pso_ = nil;
            local_shadow_pso_ = nil;
            local_shadow_instanced_pso_ = nil;
            local_shadow_masked_pso_ = nil;
            local_shadow_masked_instanced_pso_ = nil;
            point_shadow_pso_ = nil;
            point_shadow_instanced_pso_ = nil;
            point_shadow_masked_pso_ = nil;
            point_shadow_masked_instanced_pso_ = nil;
            pbr_opaque_pso_ = nil;
            pbr_masked_pso_ = nil;
            pbr_translucent_pso_ = nil;
            pbr_translucent_rt_pso_ = nil;
            pbr_instanced_opaque_pso_ = nil;
            pbr_instanced_masked_pso_ = nil;
            pbr_instanced_translucent_pso_ = nil;
            pbr_instanced_translucent_rt_pso_ = nil;
            decal_pso_ = nil;
            gtao_pso_ = nil;
            gtao_blur_pso_ = nil;
            viogi_pso_ = nil;
            viogi_compute_pso_ = nil;
            viogi_rt_compute_pso_ = nil;
            bloom_thresh_pso_ = nil;
            bloom_down_pso_ = nil;
            bloom_up_pso_ = nil;
            taa_tonemap_pso_ = nil;
            tonemap_only_pso_ = nil;
            hud_pso_ = nil;
            hud_mrt_pso_ = nil;
            linear_sampler_ = nil;
            clamp_linear_sampler_ = nil;
            clamp_nearest_sampler_ = nil;
            library_ = nil;
            queue_ = nil;
            device_ = nil;
            target_gpu_bytes_ = 0;
            allocated_gpu_bytes_ = 0;
            taa_initialized_ = false;
            metalfx_history_valid_ = false;
            initialized_ = false;
        }
    }

    bool HasCachedCustomMaterialShader(const std::string& shader_source,
                                       bool translucent) const override {
        if (!initialized_ || shader_source.empty()) return false;
        const size_t src_hash = std::hash<std::string>{}(shader_source) ^ (translucent ? 0x9E3779B97F4A7C15ULL : 0ULL);
        {
            std::lock_guard<std::mutex> lk(custom_pso_mutex_);
            auto hit = custom_pso_by_src_hash_.find(src_hash);
            if (hit != custom_pso_by_src_hash_.end() && hit->second) {
                return true;
            }
        }
        auto& ddc = DerivedDataCache::Get();
        if (ddc.IsEnabled()) {
            const std::string ddc_key = DerivedDataCache::ComputeKey(
                "metal_lib_v1", shader_source.data(), shader_source.size(), 30u);
            if (ddc.Contains(ddc_key)) return true;
        }
        return false;
    }

    bool CompileCustomMaterialShader(const Uuid7& material_id,
                                     const std::string& shader_source,
                                     bool translucent) override {
        if (!initialized_ || !material_id.IsValid() || shader_source.empty()) return false;
        const size_t src_hash = std::hash<std::string>{}(shader_source) ^ (translucent ? 0x9E3779B97F4A7C15ULL : 0ULL);
        {
            std::lock_guard<std::mutex> lk(custom_pso_mutex_);
            auto hit = custom_pso_by_src_hash_.find(src_hash);
            if (hit != custom_pso_by_src_hash_.end() && hit->second) {
                custom_material_psos_[material_id] = hit->second;
                auto ihit = custom_indirect_pso_by_src_hash_.find(src_hash);
                if (ihit != custom_indirect_pso_by_src_hash_.end() && ihit->second) {
                    custom_material_indirect_psos_[material_id] = ihit->second;
                }
                auto mhit = custom_meshlet_pso_by_src_hash_.find(src_hash);
                if (mhit != custom_meshlet_pso_by_src_hash_.end() && mhit->second) {
                    custom_meshlet_psos_[material_id] = mhit->second;
                }
                return true;
            }
        }
        @autoreleasepool {
            NSError* err = nil;
            id<MTLLibrary> lib = CompileMslToMetalLibrary(device_, shader_source, true, &err);
            if (!lib) {
                std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "compile error";
                Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Warning, "Custom material MSL compile failed: " + msg);
                return false;
            }
            id<MTLFunction> fsFn = [lib newFunctionWithName:@"custom_pbr_fs"];
            if (!fsFn) return false;
            id<MTLFunction> vsFn = [lib newFunctionWithName:@"custom_pbr_vs"];

            MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
            d.vertexFunction = vsFn ? vsFn : [library_ newFunctionWithName:@"pbr_vs"];
            d.fragmentFunction = fsFn;
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
            d.colorAttachments[2].pixelFormat = MTLPixelFormatRG8Unorm;
            d.colorAttachments[3].pixelFormat = MTLPixelFormatRG11B10Float;
            if (translucent) {
                d.colorAttachments[0].blendingEnabled = YES;
                d.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
                d.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
                d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
                d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
                d.colorAttachments[2].writeMask = MTLColorWriteMaskNone;
                d.colorAttachments[3].writeMask = MTLColorWriteMaskNone;
            }
            d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            if (@available(macOS 11.0, *)) {
                if (binary_archive_) d.binaryArchives = @[binary_archive_];
            }
            id<MTLRenderPipelineState> pso = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
            if (!pso) return false;

            // Also compile Metal 3 indirect-compatible PSO (custom_pbr_indirect_fs) for opaque non-WPO custom materials!
            id<MTLRenderPipelineState> ind_pso = nil;
            if (!translucent && !vsFn) {
                id<MTLFunction> indFs = [lib newFunctionWithName:@"custom_pbr_indirect_fs"];
                id<MTLFunction> indVs = [library_ newFunctionWithName:@"pbr_indirect_vs"];
                if (indFs && indVs) {
                    MTLRenderPipelineDescriptor* idesc = [[MTLRenderPipelineDescriptor alloc] init];
                    idesc.vertexFunction = indVs;
                    idesc.fragmentFunction = indFs;
                    idesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
                    idesc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
                    idesc.colorAttachments[2].pixelFormat = MTLPixelFormatRG8Unorm;
                    idesc.colorAttachments[3].pixelFormat = MTLPixelFormatRG11B10Float;
                    idesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                    idesc.supportIndirectCommandBuffers = YES;
                    if (@available(macOS 11.0, *)) {
                        if (binary_archive_) idesc.binaryArchives = @[binary_archive_];
                    }
                    NSError* ierr = nil;
                    ind_pso = [device_ newRenderPipelineStateWithDescriptor:idesc error:&ierr];
                    if (ind_pso && binary_archive_) {
                        if (@available(macOS 11.0, *)) {
                            NSError* addErr = nil;
                            if ([binary_archive_ addRenderPipelineFunctionsWithDescriptor:idesc error:&addErr]) {
                                binary_archive_dirty_ = true;
                            }
                        }
                    }
                }
            }

            // Also compile Metal 3 Hardware Meshlet PSO pairing meshlet_object_stage + meshlet_mesh_stage + custom_pbr_fs!
            id<MTLRenderPipelineState> meshlet_custom_pso = nil;
            if (!translucent && !vsFn && meshlet_object_fn_ && meshlet_mesh_fn_) {
                if (@available(macOS 13.0, *)) {
                    MTLMeshRenderPipelineDescriptor* md = [[MTLMeshRenderPipelineDescriptor alloc] init];
                    md.objectFunction = meshlet_object_fn_;
                    md.meshFunction = meshlet_mesh_fn_;
                    md.fragmentFunction = fsFn;
                    md.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
                    md.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
                    md.colorAttachments[2].pixelFormat = MTLPixelFormatRG8Unorm;
                    md.colorAttachments[3].pixelFormat = MTLPixelFormatRG11B10Float;
                    md.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                    md.maxTotalThreadsPerObjectThreadgroup = 32;
                    md.maxTotalThreadsPerMeshThreadgroup = 64;
                    // Issue #73: Cache mesh render pipelines in MTLBinaryArchive!
                    if (binary_archive_) md.binaryArchives = @[binary_archive_];
                    NSError* merr = nil;
                    meshlet_custom_pso = [device_ newRenderPipelineStateWithMeshDescriptor:md
                                                                                   options:MTLPipelineOptionNone
                                                                                reflection:nil
                                                                                     error:&merr];
                    if (meshlet_custom_pso && binary_archive_) {
                        NSError* addErr = nil;
                        if ([binary_archive_ addMeshRenderPipelineFunctionsWithDescriptor:md error:&addErr]) {
                            binary_archive_dirty_ = true;
                        }
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(custom_pso_mutex_);
                if (@available(macOS 11.0, *)) {
                    if (binary_archive_) {
                        NSError* addErr = nil;
                        if ([binary_archive_ addRenderPipelineFunctionsWithDescriptor:d error:&addErr]) {
                            binary_archive_dirty_ = true;
                        }
                    }
                }
                custom_pso_by_src_hash_[src_hash] = pso;
                custom_material_psos_[material_id] = pso;
                if (ind_pso) {
                    custom_indirect_pso_by_src_hash_[src_hash] = ind_pso;
                    custom_material_indirect_psos_[material_id] = ind_pso;
                }
                if (meshlet_custom_pso) {
                    custom_meshlet_pso_by_src_hash_[src_hash] = meshlet_custom_pso;
                    custom_meshlet_psos_[material_id] = meshlet_custom_pso;
                }
            }
            return true;
        }
    }

    void SetShaderCachePath(const std::string& path) override {
        shader_cache_path_ = path;
    }

    bool FlushShaderCache() override {
        std::lock_guard<std::mutex> lk(custom_pso_mutex_);
        if (!binary_archive_ || shader_cache_path_.empty()) return false;
        if (!binary_archive_dirty_) {
            std::error_code ec;
            return fs::is_regular_file(shader_cache_path_, ec);
        }
        @autoreleasepool {
            if (@available(macOS 11.0, *)) {
                std::error_code ec;
                fs::path p(shader_cache_path_);
                if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
                NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:shader_cache_path_.c_str()]];
                NSError* serr = nil;
                if ([binary_archive_ serializeToURL:url error:&serr]) {
                    binary_archive_dirty_ = false;
                    return true;
                }
            }
        }
        return false;
    }

    bool WasLastShaderCacheHit() const override { return last_shader_cache_hit_; }

    bool ReloadShaders() override {
        if (!initialized_ || !device_) return false;
        @autoreleasepool {
            {
                std::lock_guard<std::mutex> lk(custom_pso_mutex_);
                custom_material_psos_.clear();
                custom_pso_by_src_hash_.clear();
                custom_material_indirect_psos_.clear();
                custom_indirect_pso_by_src_hash_.clear();
                custom_meshlet_psos_.clear();
                custom_meshlet_pso_by_src_hash_.clear();
            }
            DrainInFlightFrames();
            rt_diag_trace_pso_ = nil;
            rt_diag_multi_bounce_pso_ = nil;
            rt_diag_library_ = nil;
            return BuildCoreShaderPipelines(false);
        }
    }

    double LastFrameGpuMs() const override {
        EnsureFrame0Synced();
        std::lock_guard<std::mutex> lk(stats_mutex_);
        return last_frame_gpu_ms_;
    }

    uint64_t SubmittedFrameSequence() const override {
        return submitted_frame_seq_;
    }

    bool CollectCompletedGpuFrameTimes(uint64_t first_seq_inclusive,
                                       uint64_t last_seq_inclusive,
                                       std::vector<double>& out_gpu_ms) override {
        out_gpu_ms.clear();
        if (!initialized_ || last_seq_inclusive < first_seq_inclusive) return false;
        DrainInFlightFrames();
        std::lock_guard<std::mutex> lk(stats_mutex_);
        for (const auto& [seq, ms] : completed_gpu_frames_) {
            if (seq >= first_seq_inclusive && seq <= last_seq_inclusive) {
                out_gpu_ms.push_back(ms);
            }
        }
        return !out_gpu_ms.empty();
    }

    std::vector<GpuMemoryEntry> GetGpuMemoryBreakdown() const override {
        std::vector<GpuMemoryEntry> out;
        out.reserve(mesh_cache_.size() + skin_asset_cache_.size() + texture_gpu_bytes_.size() + meshlet_cache_.size() + 6);
        for (const auto& [id, m] : mesh_cache_) out.push_back({id, m.is_skinned_inst ? "SkinnedInstance" : "StaticMesh", m.gpu_bytes});
        for (const auto& [id, s] : skin_asset_cache_) out.push_back({id, "SkeletalAsset", s.gpu_bytes});
        for (const auto& [id, ml] : meshlet_cache_) out.push_back({id, "MeshletMesh", ml.gpu_bytes});
        for (const auto& [id, bytes] : texture_gpu_bytes_) out.push_back({id, "Texture", bytes});
        for (const auto& [id, bytes] : rt_blas_gpu_bytes_) out.push_back({id, "RayTracingBLAS", bytes});
        if (rt_tlas_gpu_bytes_ > 0) out.push_back({Uuid7{}, "RayTracingTLAS", rt_tlas_gpu_bytes_});
        if (sdf_gpu_bytes_ > 0) out.push_back({Uuid7{}, "GlobalSDF3D", sdf_gpu_bytes_});
        if (vsm_gpu_bytes_ > 0) out.push_back({Uuid7{}, "VirtualShadowMap", vsm_gpu_bytes_});
        if (point_shadow_gpu_bytes_ > 0) out.push_back({Uuid7{}, "PointShadowCubes", point_shadow_gpu_bytes_});
        if (probe_sh_gpu_bytes_ > 0) out.push_back({Uuid7{}, "SurfaceCacheGI", probe_sh_gpu_bytes_});
        if (target_gpu_bytes_ > 0) out.push_back({Uuid7{}, "RenderTargets", target_gpu_bytes_});
        return out;
    }

    bool UploadClusteredLights(const std::vector<GpuClusteredLight>& lights) override {
        if (!initialized_ || !clustered_lights_buf_) return false;
        const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(lights.size(), 1024u));
        if (cnt > 0) {
            std::memcpy([clustered_lights_buf_ contents], lights.data(), cnt * sizeof(GpuClusteredLight));
        }
        clustered_light_count_ = cnt;
        restir_lights_explicit_ = false;
        return true;
    }

    bool UploadRestirLights(const std::vector<GpuClusteredLight>& lights) override {
        if (!initialized_ || !restir_lights_buf_) return false;
        const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(lights.size(), 1024u));
        if (cnt > 0u) {
            std::memcpy([restir_lights_buf_ contents], lights.data(), cnt * sizeof(GpuClusteredLight));
        }
        restir_light_count_ = cnt;
        restir_lights_explicit_ = true;
        return true;
    }

    void SetRayTracingSunAngularRadius(float tan_half_angle) override {
        rt_sun_tan_half_angle_ = std::clamp(tan_half_angle, 0.001f, 0.08f);
    }

    bool SupportsIndirectDraw() const override {
        return initialized_ && !is_paravirtual_ && supports_metal3_ &&
               indirect_cmd_buf_ != nil && indirect_cull_pso_ != nil;
    }

    bool SupportsAsyncCompute() const override {
        return initialized_ && !is_paravirtual_ && supports_metal3_ &&
               async_compute_queue_ != nil && async_compute_event_ != nil;
    }

    GpuIndirectStats LastGpuDrivenStats() const override {
        EnsureLatestSynced();
        std::lock_guard<std::mutex> lk(stats_mutex_);
        return last_gpu_driven_stats_;
    }

    bool ExecuteIndirectCullAndCount(const GpuFrameConstants& frame,
                                     const std::vector<GpuIndirectDrawRecord>& records,
                                     uint32_t& out_visible_count) override {
        out_visible_count = 0;
        if (!SupportsIndirectDraw() || records.empty()) return false;
        @autoreleasepool {
            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(records.size(), 16384u));
            id<MTLBuffer> recBuf = [device_ newBufferWithBytes:records.data()
                                                        length:cnt * sizeof(GpuIndirectDrawRecord)
                                                       options:MTLResourceStorageModeShared];
            if (!recBuf) return false;
            uint32_t zero = 0u;
            std::memcpy([indirect_vis_cnt_buf_ contents], &zero, sizeof(uint32_t));

            IndirectCullUniformsGpu cu{};
            ExtractFrustumPlanesFromVP(frame.view_proj, cu.frustum_planes);
            cu.record_count = cnt;
            cu.hiz_enabled = hiz_valid_ ? 1u : 0u;

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
            [cenc setComputePipelineState:indirect_cull_pso_];
            [cenc setBuffer:recBuf offset:0 atIndex:0];
            [cenc setBytes:&cu length:sizeof(cu) atIndex:1];
            [cenc setBuffer:indirect_vis_cnt_buf_ offset:0 atIndex:2];
            const NSUInteger groups = (cnt + 63u) / 64u;
            [cenc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [cenc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError && cb.error) {
                std::fprintf(stderr, "LogOooMetal: Error: Metal command buffer error: %s\n",
                             cb.error.localizedDescription ? cb.error.localizedDescription.UTF8String : "unknown");
            }
            std::memcpy(&out_visible_count, [indirect_vis_cnt_buf_ contents], sizeof(uint32_t));
            return true;
        }
    }

    bool SupportsTemporalUpscaler() const override {
        if (!initialized_ || !device_ || is_paravirtual_ || !supports_metal3_) return false;
        if (@available(macOS 13.0, *)) {
            if ([MTLFXTemporalScalerDescriptor class] && [MTLFXTemporalScalerDescriptor supportsDevice:device_]) {
                return true;
            }
        }
        return false;
    }

    void SetRenderScale(float scale) override {
        float clamped = std::clamp(scale, 0.5f, 1.0f);
        if (std::fabs(clamped - render_scale_) < 0.005f) return;
        render_scale_ = clamped;
        if (initialized_) {
            @autoreleasepool {
                DrainInFlightFrames();
                CreateTargets(width_, height_);
            }
        }
    }

    float GetRenderScale() const override { return render_scale_; }

    void SetNativeTemporalAAEnabled(bool enabled) override {
        if (enabled == native_taa_enabled_) return;
        native_taa_enabled_ = enabled;
        if (initialized_) {
            @autoreleasepool {
                DrainInFlightFrames();
                CreateTargets(width_, height_);
            }
        }
    }

    bool IsNativeTemporalAAEnabled() const override {
        return native_taa_enabled_ && (metalfx_scaler_ != nil);
    }

    bool ReadbackSkyAtmosphereLuts(GpuSkyAtmosphereLutSnapshot& out_luts) override {
        out_luts = {};
        if (!initialized_ || !device_ || !queue_ || !sky_trans_lut_tex_ || !sky_ms_lut_tex_ || !sky_aerial_lut_tex_ ||
            !sky_atmo_static_luts_baked_ || !sky_aerial_lut_valid_) {
            return false;
        }
        auto halfToFloat = [](uint16_t h) -> float {
            const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
            const uint32_t exp  = (h >> 10u) & 0x1Fu;
            const uint32_t mant = h & 0x03FFu;
            uint32_t fbits = 0u;
            if (exp == 0u) {
                if (mant == 0u) {
                    fbits = sign;
                } else {
                    float v = std::ldexp(static_cast<float>(mant), -24);
                    return (sign != 0u) ? -v : v;
                }
            } else if (exp == 31u) {
                fbits = sign | 0x7F800000u | (mant << 13u);
            } else {
                fbits = sign | ((exp + 112u) << 23u) | (mant << 13u);
            }
            float f = 0.0f;
            std::memcpy(&f, &fbits, sizeof(f));
            return f;
        };
        @autoreleasepool {
            DrainInFlightFrames();
            auto readTex = [&](id<MTLTexture> tex, uint32_t w, uint32_t h, uint32_t d, std::vector<float>& dst) -> bool {
                const NSUInteger bpr = static_cast<NSUInteger>(w) * 8u;
                const NSUInteger bpi = bpr * static_cast<NSUInteger>(h);
                const NSUInteger total = bpi * static_cast<NSUInteger>(d);
                id<MTLBuffer> buf = [device_ newBufferWithLength:total options:MTLResourceStorageModeShared];
                if (!buf) return false;
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromTexture:tex
                          sourceSlice:0
                          sourceLevel:0
                         sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(w, h, d)
                             toBuffer:buf
                    destinationOffset:0
               destinationBytesPerRow:bpr
             destinationBytesPerImage:bpi];
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const uint16_t* src = static_cast<const uint16_t*>([buf contents]);
                const size_t count = static_cast<size_t>(w) * h * d * 4u;
                dst.resize(count);
                for (size_t i = 0; i < count; ++i) dst[i] = halfToFloat(src[i]);
                return true;
            };
            out_luts.trans_w = static_cast<uint32_t>(sky_trans_lut_tex_.width);
            out_luts.trans_h = static_cast<uint32_t>(sky_trans_lut_tex_.height);
            out_luts.ms_w    = static_cast<uint32_t>(sky_ms_lut_tex_.width);
            out_luts.ms_h    = static_cast<uint32_t>(sky_ms_lut_tex_.height);
            out_luts.aerial_w = static_cast<uint32_t>(sky_aerial_lut_tex_.width);
            out_luts.aerial_h = static_cast<uint32_t>(sky_aerial_lut_tex_.height);
            out_luts.aerial_d = static_cast<uint32_t>(sky_aerial_lut_tex_.depth);
            out_luts.valid = readTex(sky_trans_lut_tex_, out_luts.trans_w, out_luts.trans_h, 1u, out_luts.transmittance_rgba) &&
                             readTex(sky_ms_lut_tex_, out_luts.ms_w, out_luts.ms_h, 1u, out_luts.multiscatter_rgba) &&
                             readTex(sky_aerial_lut_tex_, out_luts.aerial_w, out_luts.aerial_h, out_luts.aerial_d, out_luts.aerial_rgba);
            return out_luts.valid;
        }
    }

    std::vector<PassTimingEntry> LastPassTimings() const override {
        EnsureFrame0Synced();
        std::lock_guard<std::mutex> lk(stats_mutex_);
        return last_pass_timings_;
    }

    GpuFrameTimingSummary LastFrameTimingSummary() const override {
        EnsureFrame0Synced();
        std::lock_guard<std::mutex> lk(stats_mutex_);
        return last_frame_timing_summary_;
    }

    void SetGpuTimestampCountersEnabled(bool enabled) override {
        gpu_timestamp_counters_enabled_ = enabled;
    }

    bool AreGpuTimestampCountersEnabled() const override {
        return supports_stage_timestamps_ && gpu_timestamp_counters_enabled_;
    }

    void SetExplicitGpuProfiling(bool enabled) override {
        explicit_gpu_profiling_ = enabled;
    }

    bool IsExplicitGpuProfilingEnabled() const override {
        return explicit_gpu_profiling_;
    }

    void WaitForGpuPassTimings() override {
        DrainInFlightFrames();
    }

    uint64_t AllocatedGpuBytes() const override { return allocated_gpu_bytes_; }

    GpuRayTracingCapabilities GetRayTracingCapabilities() const override {
        if (!initialized_ || !device_) return GpuRayTracingCapabilities{};
        return ProbeMetalRtCaps(device_, is_paravirtual_);
    }

    void SetRayTracingResolutionDivisor(uint32_t divisor) override {
        const uint32_t clamped = (divisor >= 4u) ? 4u : 2u;
        if (clamped == rt_res_divisor_) return;
        rt_res_divisor_ = clamped;
        if (initialized_ && (rt_out_tex_ || rt_refl_ao_raw_tex_)) {
            @autoreleasepool {
                DrainInFlightFrames();
                // Issue #152: In decoupled mode, 1/4-res diffuse GI / SVGF history + 1/2-res GBuffer history
                // + full-res direct RT targets have fixed dimensions independent of rt_res_divisor_.
                // Only reallocate the 1/div-res rt_refl_ao_* targets so diffuse GI history transitions seamlessly!
                if (rt_diag_enabled_) {
                    ReleaseRtTargets();
                } else {
                    ReleaseRtDivisorTargets();
                }
            }
        }
    }

    void SetRayTracingDispatchLimits(const GpuRtDispatchLimits& limits) override {
        rt_dispatch_limits_.max_reflection_bounces = std::min(limits.max_reflection_bounces, 2u);
        rt_dispatch_limits_.gi_candidates_per_sample = std::min(limits.gi_candidates_per_sample, 2u);
        rt_dispatch_limits_explicit_ = true;
    }

    bool EnsureRtDiagPipelines() {
        if (!initialized_ || !device_ || !supports_metal3_ || is_paravirtual_) return false;
        if (rt_diag_trace_pso_ && rt_diag_multi_bounce_pso_) return true;
        @autoreleasepool {
            std::string shader_err;
            std::string src = LoadMetalShaderSource(&shader_err);
            if (src.empty()) return false;
            std::string diag_src = "#define OOO_RT_DIAG_COUNTERS 1\n" + src;
            NSError* err = nil;
            rt_diag_library_ = CompileMslToMetalLibrary(device_, diag_src, true, &err);
            if (!rt_diag_library_) {
                std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "unknown shader error";
                Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Warning,
                    "Diagnostic RT shader compile failed: " + msg);
                return false;
            }
            auto makeDiagPso = [&](NSString* fnName) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [rt_diag_library_ newFunctionWithName:fnName];
                if (!fn) return nil;
                MTLComputePipelineDescriptor* cd = [[MTLComputePipelineDescriptor alloc] init];
                cd.computeFunction = fn;
                cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                NSError* cerr = nil;
                id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithDescriptor:cd
                                                                                         options:MTLPipelineOptionNone
                                                                                      reflection:nil
                                                                                           error:&cerr];
                if (!pso) {
                    std::string msg = cerr ? std::string([[cerr localizedDescription] UTF8String]) : "nil pso";
                    Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Warning,
                        std::string("Diagnostic RT compute PSO failed for ") + [fnName UTF8String] + ": " + msg);
                }
                return pso;
            };
            rt_diag_trace_pso_ = makeDiagPso(@"rt_shadows_reflections_gi_kernel");
            rt_diag_multi_bounce_pso_ = makeDiagPso(@"rt_multi_bounce_gi_kernel");
            return (rt_diag_trace_pso_ != nil && rt_diag_multi_bounce_pso_ != nil);
        }
    }

    void SetRayTracingDiagnosticsEnabled(bool enabled) override {
        const bool prev = rt_diag_enabled_;
        if (!enabled) {
            rt_diag_enabled_ = false;
        } else if (EnsureRtDiagPipelines()) {
            rt_diag_enabled_ = true;
        } else {
            rt_diag_enabled_ = false;
        }
        if (rt_diag_enabled_ != prev) {
            ReleaseRtTargets();
        }
    }

    bool IsRayTracingDiagnosticsEnabled() const override {
        return rt_diag_enabled_ && (rt_diag_trace_pso_ != nil) && (rt_diag_multi_bounce_pso_ != nil);
    }

    GpuRtDiagnosticQueryCounts LastRayTracingDiagnosticQueryCounts() const override {
        std::lock_guard<std::mutex> lk(stats_mutex_);
        return last_rt_diag_counts_;
    }

    void GetLastRayTracingPassInfo(bool& out_pass_enabled, uint32_t& out_internal_w, uint32_t& out_internal_h) const override {
        out_pass_enabled = last_rt_pass_enabled_;
        out_internal_w = last_rt_internal_w_;
        out_internal_h = last_rt_internal_h_;
    }

    id<MTLBuffer> EnsureRtScratchBuffer(NSUInteger min_bytes) {
        const NSUInteger max_len = static_cast<NSUInteger>(device_.maxBufferLength);
        if (min_bytes > max_len) return nil;
        const NSUInteger floor_bytes = std::min<NSUInteger>(65536u, max_len);
        const NSUInteger need = std::max<NSUInteger>(min_bytes, floor_bytes);
        if (need > 4u * 1024u * 1024u) {
            // One-shot large BLAS/TLAS build scratch: let Metal release it as soon as the build CB completes!
            return [device_ newBufferWithLength:need options:MTLResourceStorageModePrivate];
        }
        if (!rt_scratch_buf_ || rt_scratch_buf_.length < need) {
            rt_scratch_buf_ = [device_ newBufferWithLength:need options:MTLResourceStorageModePrivate];
        }
        return rt_scratch_buf_;
    }

    bool BuildRayTracingBLAS(const Uuid7& mesh_id) override {
        if (!SupportsRayTracingApi()) return false;
        auto it = mesh_cache_.find(mesh_id);
        if (it == mesh_cache_.end() || !it->second.vbuf || !it->second.ibuf || it->second.icount < 3) return false;
        if (@available(macOS 12.0, *)) {
            @autoreleasepool {
                FlushPendingUploads(false);
                MTLAccelerationStructureTriangleGeometryDescriptor* geo =
                    [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                geo.vertexBuffer = it->second.vbuf;
                geo.vertexStride = sizeof(GpuVertex);
                geo.vertexFormat = MTLAttributeFormatFloat3;
                geo.indexBuffer = it->second.ibuf;
                geo.indexType = it->second.use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
                geo.triangleCount = it->second.icount / 3;

                MTLPrimitiveAccelerationStructureDescriptor* desc =
                    [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                desc.geometryDescriptors = @[geo];
                desc.usage = MTLAccelerationStructureUsageRefit;

                MTLAccelerationStructureSizes sizes = [device_ accelerationStructureSizesWithDescriptor:desc];
                id<MTLAccelerationStructure> as = [device_ newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                id<MTLBuffer> scratch = EnsureRtScratchBuffer(sizes.buildScratchBufferSize);
                if (!as || !scratch) return false;

                // Issue #68: Async commit (GPU executes BLAS build strictly before TLAS/RT on same queue)
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
                [enc buildAccelerationStructure:as descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
                [enc endEncoding];
                [cb commit];
                rt_blas_cache_[mesh_id] = as;
                rt_blas_tri_counts_[mesh_id] = it->second.icount / 3u;
                auto old_it = rt_blas_gpu_bytes_.find(mesh_id);
                if (old_it != rt_blas_gpu_bytes_.end()) allocated_gpu_bytes_ -= old_it->second;
                rt_blas_gpu_bytes_[mesh_id] = sizes.accelerationStructureSize;
                allocated_gpu_bytes_ += sizes.accelerationStructureSize;
                return true;
            }
        }
        return false;
    }

    uint32_t BuildRayTracingBLASBatch(const std::vector<Uuid7>& mesh_ids,
                                      double max_ms,
                                      std::vector<Uuid7>* out_built = nullptr) override {
        if (!SupportsRayTracingApi() || mesh_ids.empty()) return 0u;
        if (@available(macOS 12.0, *)) {
            @autoreleasepool {
                FlushPendingUploads(false);
                const auto t_start = std::chrono::steady_clock::now();
                uint32_t built_total = 0u;
                size_t idx = 0u;
                constexpr NSUInteger kMaxChunkScratch = 32u * 1024u * 1024u;
                struct PendingBlasMtl {
                    Uuid7 mesh_id;
                    id<MTLAccelerationStructure> as;
                    MTLPrimitiveAccelerationStructureDescriptor* desc;
                    NSUInteger scratch_off;
                    NSUInteger as_bytes;
                    uint32_t tri_cnt;
                };
                while (idx < mesh_ids.size()) {
                    if (built_total > 0u && max_ms > 0.0) {
                        const double elapsed_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_start).count();
                        if (elapsed_ms >= max_ms) break;
                    }
                    std::vector<PendingBlasMtl> chunk;
                    chunk.reserve(64u);
                    NSUInteger total_scratch = 0u;
                    while (idx < mesh_ids.size() && chunk.size() < 64u) {
                        const Uuid7 mesh_id = mesh_ids[idx++];
                        auto it = mesh_cache_.find(mesh_id);
                        if (it == mesh_cache_.end() || !it->second.vbuf || !it->second.ibuf || it->second.icount < 3) {
                            continue;
                        }
                        MTLAccelerationStructureTriangleGeometryDescriptor* geo =
                            [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                        geo.vertexBuffer = it->second.vbuf;
                        geo.vertexStride = sizeof(GpuVertex);
                        geo.vertexFormat = MTLAttributeFormatFloat3;
                        geo.indexBuffer = it->second.ibuf;
                        geo.indexType = it->second.use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
                        geo.triangleCount = it->second.icount / 3u;

                        MTLPrimitiveAccelerationStructureDescriptor* desc =
                            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                        desc.geometryDescriptors = @[geo];
                        desc.usage = MTLAccelerationStructureUsageRefit;

                        MTLAccelerationStructureSizes sizes = [device_ accelerationStructureSizesWithDescriptor:desc];
                        const NSUInteger scr_aligned = (std::max<NSUInteger>(sizes.buildScratchBufferSize, 256u) + 255u) & ~NSUInteger(255u);
                        if (!chunk.empty() && total_scratch + scr_aligned > kMaxChunkScratch) {
                            --idx;
                            break;
                        }
                        id<MTLAccelerationStructure> as = [device_ newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                        if (!as) continue;
                        PendingBlasMtl op{};
                        op.mesh_id = mesh_id;
                        op.as = as;
                        op.desc = desc;
                        op.scratch_off = total_scratch;
                        op.as_bytes = sizes.accelerationStructureSize;
                        op.tri_cnt = it->second.icount / 3u;
                        total_scratch += scr_aligned;
                        chunk.push_back(op);
                    }
                    if (chunk.empty()) continue;
                    // Dedicated private scratch buffer per batch CB so concurrent/queued CBs never alias scratch memory!
                    id<MTLBuffer> scratch = [device_ newBufferWithLength:std::max<NSUInteger>(total_scratch, 65536u)
                                                                 options:MTLResourceStorageModePrivate];
                    if (!scratch) break;
                    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                    id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
                    for (const auto& op : chunk) {
                        [enc buildAccelerationStructure:op.as
                                             descriptor:op.desc
                                          scratchBuffer:scratch
                                    scratchBufferOffset:op.scratch_off];
                    }
                    [enc endEncoding];
                    [cb commit];
                    for (const auto& op : chunk) {
                        rt_blas_cache_[op.mesh_id] = op.as;
                        rt_blas_tri_counts_[op.mesh_id] = op.tri_cnt;
                        auto old_it = rt_blas_gpu_bytes_.find(op.mesh_id);
                        if (old_it != rt_blas_gpu_bytes_.end()) allocated_gpu_bytes_ -= old_it->second;
                        rt_blas_gpu_bytes_[op.mesh_id] = op.as_bytes;
                        allocated_gpu_bytes_ += op.as_bytes;
                        if (out_built) out_built->push_back(op.mesh_id);
                        ++built_total;
                    }
                }
                return built_total;
            }
        }
        return 0u;
    }

    GpuBlasRefitStats LastBlasRefitStats() const override {
        ReapCompletedRtRefitCbs(false);
        GpuBlasRefitStats s{};
        s.op_count           = last_blas_refit_op_count_;
        s.batch_count        = last_blas_refit_batch_count_;
        s.overlap_count      = last_blas_refit_overlap_count_;
        s.scratch_bytes      = last_blas_refit_scratch_bytes_;
        s.completed_cb_count = rt_refit_completed_cb_count_;
        s.error_cb_count     = rt_refit_error_cb_count_;
        return s;
    }

    void SetRayTracingRefitScratchBudgetCap(size_t max_bytes) override {
        rt_refit_scratch_cap_override_ = max_bytes;
    }

    bool RefitRayTracingBLAS(const Uuid7& mesh_id) override {
        if (!SupportsRayTracingApi()) return false;
        auto mit = mesh_cache_.find(mesh_id);
        if (mit == mesh_cache_.end() || !mit->second.vbuf || !mit->second.ibuf || mit->second.icount < 3) return false;
        auto bit = rt_blas_cache_.find(mesh_id);
        const uint32_t tri_cnt = mit->second.icount / 3u;
        auto tit = rt_blas_tri_counts_.find(mesh_id);
        if (tit != rt_blas_tri_counts_.end() && tit->second != tri_cnt) {
            // Topology changed: evict stale cached submesh BLASes for this mesh before rebuilding parent BLAS.
            for (auto sit = rt_submesh_blas_cache_.begin(); sit != rt_submesh_blas_cache_.end(); ) {
                if (sit->first.mesh_id == mesh_id) {
                    auto gb = rt_submesh_blas_gpu_bytes_.find(sit->first);
                    if (gb != rt_submesh_blas_gpu_bytes_.end()) {
                        allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, gb->second);
                        rt_submesh_blas_gpu_bytes_.erase(gb);
                    }
                    sit = rt_submesh_blas_cache_.erase(sit);
                } else {
                    ++sit;
                }
            }
            return BuildRayTracingBLAS(mesh_id);
        }
        bool parent_just_built = false;
        if (bit == rt_blas_cache_.end() || !bit->second || tit == rt_blas_tri_counts_.end()) {
            if (!BuildRayTracingBLAS(mesh_id)) return false;
            bool has_submeshes = false;
            for (const auto& [skey, sblas] : rt_submesh_blas_cache_) {
                if (skey.mesh_id == mesh_id && sblas && skey.index_count >= 3u &&
                    skey.first_index + skey.index_count <= mit->second.icount) {
                    has_submeshes = true;
                    break;
                }
            }
            if (!has_submeshes) return true;
            parent_just_built = true;
            bit = rt_blas_cache_.find(mesh_id);
        }
        if (@available(macOS 12.0, *)) {
            @autoreleasepool {
                FlushPendingUploads(false);
                // Issue #153: Collect parent + all cached multi-section submesh BLAS refits and pack into
                // strictly disjoint 256-byte-aligned scratch offsets per encoder (splitting into sequential
                // encoders if total aligned scratch ever exceeds device_.maxBufferLength).
                struct PendingRefitOp {
                    id<MTLAccelerationStructure> as;
                    MTLPrimitiveAccelerationStructureDescriptor* desc;
                    size_t scratch_bytes;
                };
                std::vector<PendingRefitOp> refit_ops;
                refit_ops.reserve(1u + rt_submesh_blas_cache_.size());

                if (!parent_just_built && bit != rt_blas_cache_.end() && bit->second) {
                    MTLAccelerationStructureTriangleGeometryDescriptor* geo =
                        [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                    geo.vertexBuffer = mit->second.vbuf;
                    geo.vertexStride = sizeof(GpuVertex);
                    geo.vertexFormat = MTLAttributeFormatFloat3;
                    geo.indexBuffer = mit->second.ibuf;
                    geo.indexType = mit->second.use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
                    geo.triangleCount = tri_cnt;

                    MTLPrimitiveAccelerationStructureDescriptor* desc =
                        [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                    desc.geometryDescriptors = @[geo];
                    desc.usage = MTLAccelerationStructureUsageRefit;

                    MTLAccelerationStructureSizes sizes = [device_ accelerationStructureSizesWithDescriptor:desc];
                    refit_ops.push_back({bit->second, desc, static_cast<size_t>(sizes.refitScratchBufferSize)});
                }

                struct SubmeshRefitEntry {
                    RtSubmeshKey key;
                    id<MTLAccelerationStructure> as;
                };
                std::vector<SubmeshRefitEntry> matching_submeshes;
                for (const auto& [skey, sblas] : rt_submesh_blas_cache_) {
                    if (skey.mesh_id != mesh_id || !sblas || skey.index_count < 3u ||
                        skey.first_index + skey.index_count > mit->second.icount) continue;
                    matching_submeshes.push_back({skey, sblas});
                }
                std::sort(matching_submeshes.begin(), matching_submeshes.end(),
                          [](const SubmeshRefitEntry& a, const SubmeshRefitEntry& b) {
                              if (a.key.first_index != b.key.first_index) return a.key.first_index < b.key.first_index;
                              return a.key.index_count < b.key.index_count;
                          });

                for (const auto& sm : matching_submeshes) {
                    MTLAccelerationStructureTriangleGeometryDescriptor* sgeo =
                        [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                    sgeo.vertexBuffer = mit->second.vbuf;
                    sgeo.vertexStride = sizeof(GpuVertex);
                    sgeo.vertexFormat = MTLAttributeFormatFloat3;
                    sgeo.indexBuffer = mit->second.ibuf;
                    sgeo.indexBufferOffset = static_cast<NSUInteger>(sm.key.first_index) *
                                             (mit->second.use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t));
                    sgeo.indexType = mit->second.use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
                    sgeo.triangleCount = sm.key.index_count / 3u;
                    MTLPrimitiveAccelerationStructureDescriptor* sdesc =
                        [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                    sdesc.geometryDescriptors = @[sgeo];
                    sdesc.usage = MTLAccelerationStructureUsageRefit;
                    MTLAccelerationStructureSizes ssizes = [device_ accelerationStructureSizesWithDescriptor:sdesc];
                    refit_ops.push_back({sm.as, sdesc, static_cast<size_t>(ssizes.refitScratchBufferSize)});
                }

                if (refit_ops.empty()) return true;

                std::vector<size_t> scratch_sizes;
                scratch_sizes.reserve(refit_ops.size());
                for (const auto& op : refit_ops) scratch_sizes.push_back(op.scratch_bytes);

                GpuBlasRefitScratchPlan plan{};
                const size_t device_max_len = static_cast<size_t>(device_.maxBufferLength);
                const size_t max_buf_len = (rt_refit_scratch_cap_override_ > 0u)
                    ? std::min<size_t>(rt_refit_scratch_cap_override_, device_max_len)
                    : device_max_len;
                if (!PlanBlasRefitScratchBatches(scratch_sizes, max_buf_len, plan, 256u)) {
                    return false;
                }

                id<MTLBuffer> scratch = EnsureRtScratchBuffer(static_cast<NSUInteger>(plan.max_batch_bytes));
                if (!scratch) return false;

                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                if (!cb) return false;

                const size_t num_batches = plan.batch_totals.size();
                for (size_t b = 0u; b < num_batches; ++b) {
                    id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
                    if (!enc) return false;
                    for (const auto& a : plan.assignments) {
                        if (a.batch_index != b) continue;
                        const auto& op = refit_ops[a.op_index];
                        [enc refitAccelerationStructure:op.as
                                             descriptor:op.desc
                                            destination:op.as
                                          scratchBuffer:scratch
                                    scratchBufferOffset:static_cast<NSUInteger>(a.offset)];
                    }
                    [enc endEncoding];
                }

                ReapCompletedRtRefitCbs(false);
                last_blas_refit_op_count_ = static_cast<uint32_t>(refit_ops.size());
                last_blas_refit_batch_count_ = static_cast<uint32_t>(num_batches);
                last_blas_refit_overlap_count_ = static_cast<uint32_t>(plan.overlap_count);
                last_blas_refit_scratch_bytes_ = static_cast<uint64_t>(plan.max_batch_bytes);
                [cb commit];
                pending_rt_refit_cbs_.push_back(cb);
                return true;
            }
        }
        return false;
    }

    void ClearRayTracingTLAS() {
        @autoreleasepool {
            DrainInFlightFrames();
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, rt_tlas_gpu_bytes_);
            rt_tlas_gpu_bytes_ = 0u;
            rt_tlas_ = nil;
            rt_instance_meta_buf_ = nil;
            rt_instance_geom_buf_ = nil;
            rt_bindless_resources_.clear();
            rt_tlas_has_masked_ = false;
            rt_instance_meta_count_ = 0u;
        }
    }

    bool BuildRayTracingTLAS(const std::vector<RtInstanceDesc>& instances) override {
        if (!SupportsRayTracingApi()) return false;
        if (instances.empty()) {
            // Issue #154: Empty instance list must actively clear stale TLAS state so ray queries cannot hit prior geometry.
            ClearRayTracingTLAS();
            return false;
        }
        if (@available(macOS 12.0, *)) {
            @autoreleasepool {
                FlushPendingUploads(false);
                NSMutableArray<id<MTLAccelerationStructure>>* blasList = [NSMutableArray array];
                std::unordered_map<RtSubmeshKey, uint32_t, RtSubmeshKeyHash> blasIndexByKey;
                std::vector<MTLAccelerationStructureInstanceDescriptor> descs;
                std::vector<GpuRtInstanceMeta> metas;
                std::vector<GpuRtInstanceGeomGpu> geoms;
                std::vector<id<MTLResource>> bindless_res;
                std::unordered_set<const void*> seen_bindless_res;
                auto trackBindlessRes = [&](id<MTLResource> r) {
                    if (!r) return;
                    if (seen_bindless_res.insert((__bridge const void*)r).second) {
                        bindless_res.push_back(r);
                    }
                };
                if (white_tex_) trackBindlessRes(white_tex_);
                descs.reserve(instances.size());
                metas.reserve(instances.size());
                geoms.reserve(instances.size());

                // Batch any missing BLAS builds into the SAME command buffer as the TLAS build (Issue #68!)
                struct PendingBlasBuild {
                    id<MTLAccelerationStructure> as;
                    MTLPrimitiveAccelerationStructureDescriptor* desc;
                    NSUInteger scratch_sz;
                };
                std::vector<PendingBlasBuild> pending_blases;
                NSUInteger max_scratch_sz = 256u;
                bool any_masked = false;

                for (const auto& inst : instances) {
                    auto mit = mesh_cache_.find(inst.mesh_id);
                    const bool has_mesh_bufs = (mit != mesh_cache_.end() && mit->second.vbuf && mit->second.ibuf && mit->second.icount >= 3u);
                    const bool is_submesh = has_mesh_bufs && (inst.index_count >= 3u) &&
                                            (inst.first_index + inst.index_count <= mit->second.icount) &&
                                            (inst.first_index > 0u || inst.index_count < mit->second.icount);
                    const uint32_t eff_first_idx = is_submesh ? inst.first_index : 0u;
                    const uint32_t eff_idx_cnt   = is_submesh ? inst.index_count : (has_mesh_bufs ? mit->second.icount : 0u);
                    const RtSubmeshKey bkey{inst.mesh_id, eff_first_idx, is_submesh ? eff_idx_cnt : 0u};

                    id<MTLAccelerationStructure> blas_as = nil;
                    if (is_submesh) {
                        auto sbit = rt_submesh_blas_cache_.find(bkey);
                        if (sbit != rt_submesh_blas_cache_.end() && sbit->second) {
                            blas_as = sbit->second;
                        } else if (has_mesh_bufs) {
                            MTLAccelerationStructureTriangleGeometryDescriptor* geo =
                                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                            geo.vertexBuffer = mit->second.vbuf;
                            geo.vertexStride = sizeof(GpuVertex);
                            geo.vertexFormat = MTLAttributeFormatFloat3;
                            geo.indexBuffer = mit->second.ibuf;
                            geo.indexBufferOffset = static_cast<NSUInteger>(eff_first_idx) *
                                                    (mit->second.use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t));
                            geo.indexType = mit->second.use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
                            geo.triangleCount = eff_idx_cnt / 3u;
                            MTLPrimitiveAccelerationStructureDescriptor* bdesc =
                                [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                            bdesc.geometryDescriptors = @[geo];
                            bdesc.usage = MTLAccelerationStructureUsageRefit;
                            MTLAccelerationStructureSizes bsizes = [device_ accelerationStructureSizesWithDescriptor:bdesc];
                            id<MTLAccelerationStructure> bas = [device_ newAccelerationStructureWithSize:bsizes.accelerationStructureSize];
                            if (bas) {
                                rt_submesh_blas_cache_[bkey] = bas;
                                auto old_it = rt_submesh_blas_gpu_bytes_.find(bkey);
                                if (old_it != rt_submesh_blas_gpu_bytes_.end()) allocated_gpu_bytes_ -= old_it->second;
                                rt_submesh_blas_gpu_bytes_[bkey] = bsizes.accelerationStructureSize;
                                allocated_gpu_bytes_ += bsizes.accelerationStructureSize;
                                max_scratch_sz = std::max(max_scratch_sz, bsizes.buildScratchBufferSize);
                                pending_blases.push_back({bas, bdesc, bsizes.buildScratchBufferSize});
                                blas_as = bas;
                            }
                        }
                    } else {
                        if (rt_blas_cache_.find(inst.mesh_id) == rt_blas_cache_.end() && has_mesh_bufs) {
                            MTLAccelerationStructureTriangleGeometryDescriptor* geo =
                                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                            geo.vertexBuffer = mit->second.vbuf;
                            geo.vertexStride = sizeof(GpuVertex);
                            geo.vertexFormat = MTLAttributeFormatFloat3;
                            geo.indexBuffer = mit->second.ibuf;
                            geo.indexType = mit->second.use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
                            geo.triangleCount = mit->second.icount / 3u;
                            MTLPrimitiveAccelerationStructureDescriptor* bdesc =
                                [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                            bdesc.geometryDescriptors = @[geo];
                            bdesc.usage = MTLAccelerationStructureUsageRefit;
                            MTLAccelerationStructureSizes bsizes = [device_ accelerationStructureSizesWithDescriptor:bdesc];
                            id<MTLAccelerationStructure> bas = [device_ newAccelerationStructureWithSize:bsizes.accelerationStructureSize];
                            if (bas) {
                                rt_blas_cache_[inst.mesh_id] = bas;
                                rt_blas_tri_counts_[inst.mesh_id] = mit->second.icount / 3u;
                                auto old_it = rt_blas_gpu_bytes_.find(inst.mesh_id);
                                if (old_it != rt_blas_gpu_bytes_.end()) allocated_gpu_bytes_ -= old_it->second;
                                rt_blas_gpu_bytes_[inst.mesh_id] = bsizes.accelerationStructureSize;
                                allocated_gpu_bytes_ += bsizes.accelerationStructureSize;
                                max_scratch_sz = std::max(max_scratch_sz, bsizes.buildScratchBufferSize);
                                pending_blases.push_back({bas, bdesc, bsizes.buildScratchBufferSize});
                            }
                        }
                        auto bit = rt_blas_cache_.find(inst.mesh_id);
                        if (bit != rt_blas_cache_.end() && bit->second) blas_as = bit->second;
                    }
                    if (!blas_as) continue;

                    uint32_t bidx = 0;
                    auto iit = blasIndexByKey.find(bkey);
                    if (iit == blasIndexByKey.end()) {
                        bidx = static_cast<uint32_t>(blasList.count);
                        [blasList addObject:blas_as];
                        blasIndexByKey[bkey] = bidx;
                    } else {
                        bidx = iit->second;
                    }
                    MTLAccelerationStructureInstanceDescriptor d{};
                    d.options = MTLAccelerationStructureInstanceOptionOpaque;
                    d.mask = inst.mask;
                    if ((inst.mask & 0x02u) != 0u) any_masked = true;
                    d.intersectionFunctionTableOffset = 0;
                    d.accelerationStructureIndex = bidx;
                    for (int c = 0; c < 4; ++c) {
                        d.transformationMatrix.columns[c][0] = inst.transform.m[c * 4 + 0];
                        d.transformationMatrix.columns[c][1] = inst.transform.m[c * 4 + 1];
                        d.transformationMatrix.columns[c][2] = inst.transform.m[c * 4 + 2];
                    }
                    descs.push_back(d);

                    GpuRtInstanceMeta meta{};
                    meta.albedo_rough[0] = inst.albedo[0];
                    meta.albedo_rough[1] = inst.albedo[1];
                    meta.albedo_rough[2] = inst.albedo[2];
                    meta.albedo_rough[3] = inst.roughness;
                    meta.emissive_flags[0] = inst.emissive[0];
                    meta.emissive_flags[1] = inst.emissive[1];
                    meta.emissive_flags[2] = inst.emissive[2];
                    meta.emissive_flags[3] = (inst.emissive[0] + inst.emissive[1] + inst.emissive[2] > 0.01f) ? 1.0f : 0.0f;
                    metas.push_back(meta);

                    // Phase 1: Populate Metal 3 bindless geometry & albedo texture descriptor (zero buffer duplication!)
                    GpuRtInstanceGeomGpu geom{};
                    const float sx = std::sqrt(inst.transform.m[0]*inst.transform.m[0] + inst.transform.m[1]*inst.transform.m[1] + inst.transform.m[2]*inst.transform.m[2]);
                    const float sy = std::sqrt(inst.transform.m[4]*inst.transform.m[4] + inst.transform.m[5]*inst.transform.m[5] + inst.transform.m[6]*inst.transform.m[6]);
                    const float sz = std::sqrt(inst.transform.m[8]*inst.transform.m[8] + inst.transform.m[9]*inst.transform.m[9] + inst.transform.m[10]*inst.transform.m[10]);
                    const float approx_scale = std::max(1e-3f, (sx + sy + sz) * (1.0f / 3.0f));
                    geom.tint_scale[0] = std::clamp(inst.tint_color[0], 0.0f, 3.5f);
                    geom.tint_scale[1] = std::clamp(inst.tint_color[1], 0.0f, 3.5f);
                    geom.tint_scale[2] = std::clamp(inst.tint_color[2], 0.0f, 3.5f);
                    geom.tint_scale[3] = approx_scale;
                    if (@available(macOS 13.0, *)) {
                        geom.albedo_tex = white_tex_ ? white_tex_.gpuResourceID._impl : 0ULL;
                        uint32_t gflags = 0u;
                        if (has_mesh_bufs) {
                            geom.vbuf = mit->second.vbuf.gpuAddress;
                            geom.ibuf32 = mit->second.use_16bit_indices ? 0ULL : mit->second.ibuf.gpuAddress;
                            geom.ibuf16 = mit->second.use_16bit_indices ? mit->second.ibuf.gpuAddress : 0ULL;
                            geom.geom_info[0] = eff_first_idx;
                            geom.geom_info[1] = eff_first_idx + eff_idx_cnt;
                            geom.geom_info[2] = mit->second.vcount;
                            gflags |= 8u; // valid_geom
                            if (mit->second.use_16bit_indices) gflags |= 2u;
                            trackBindlessRes(mit->second.vbuf);
                            trackBindlessRes(mit->second.ibuf);
                        }
                        if (inst.texture_id.IsValid()) {
                            auto tit = texture_cache_.find(inst.texture_id);
                            if (tit != texture_cache_.end() && tit->second) {
                                geom.albedo_tex = tit->second.gpuResourceID._impl;
                                gflags |= 1u; // has_tex
                                if (inst.tex_is_srgb || srgb_textures_.count(inst.texture_id) > 0u) {
                                    gflags |= 4u; // is_hw_srgb
                                }
                                trackBindlessRes(tit->second);
                            }
                        }
                        if ((inst.mask & 0x02u) != 0u) gflags |= 16u; // masked alpha-cutout foliage
                        geom.geom_info[3] = gflags;
                    }
                    geoms.push_back(geom);
                }
                if (descs.empty() || blasList.count == 0) {
                    // Issue #154: Non-empty request with 0 valid BLASes must also clear stale TLAS state.
                    ClearRayTracingTLAS();
                    return false;
                }

                id<MTLBuffer> metaBuf = [device_ newBufferWithBytes:metas.data()
                                                             length:metas.size() * sizeof(GpuRtInstanceMeta)
                                                            options:MTLResourceStorageModeShared];
                id<MTLBuffer> geomBuf = [device_ newBufferWithBytes:geoms.data()
                                                             length:geoms.size() * sizeof(GpuRtInstanceGeomGpu)
                                                            options:MTLResourceStorageModeShared];
                id<MTLBuffer> instBuf = [device_ newBufferWithBytes:descs.data()
                                                             length:descs.size() * sizeof(MTLAccelerationStructureInstanceDescriptor)
                                                            options:MTLResourceStorageModeShared];
                MTLInstanceAccelerationStructureDescriptor* tdesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
                tdesc.instancedAccelerationStructures = blasList;
                tdesc.instanceCount = descs.size();
                tdesc.instanceDescriptorBuffer = instBuf;

                MTLAccelerationStructureSizes sizes = [device_ accelerationStructureSizesWithDescriptor:tdesc];
                max_scratch_sz = std::max(max_scratch_sz, sizes.buildScratchBufferSize);
                id<MTLAccelerationStructure> tlas = [device_ newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                id<MTLBuffer> scratch = EnsureRtScratchBuffer(max_scratch_sz);
                id<MTLCommandBuffer> cb = (metaBuf && geomBuf && instBuf && tlas && scratch) ? [queue_ commandBuffer] : nil;
                if (!cb) return false;

                // Single batched async command buffer: build missing BLASes then build TLAS!
                for (const auto& pb : pending_blases) {
                    id<MTLAccelerationStructureCommandEncoder> benc = [cb accelerationStructureCommandEncoder];
                    [benc buildAccelerationStructure:pb.as descriptor:pb.desc scratchBuffer:scratch scratchBufferOffset:0];
                    [benc endEncoding];
                }
                {
                    id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
                    [enc buildAccelerationStructure:tlas descriptor:tdesc scratchBuffer:scratch scratchBufferOffset:0];
                    [enc endEncoding];
                }
                [cb commit];

                rt_instance_meta_buf_ = metaBuf;
                rt_instance_geom_buf_ = geomBuf;
                rt_bindless_resources_ = std::move(bindless_res);
                rt_tlas_has_masked_ = any_masked;
                rt_instance_meta_count_ = static_cast<uint32_t>(metas.size());
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, rt_tlas_gpu_bytes_);
                rt_tlas_ = tlas;
                rt_tlas_gpu_bytes_ = sizes.accelerationStructureSize;
                allocated_gpu_bytes_ += rt_tlas_gpu_bytes_;
                return true;
            }
        }
        return false;
    }

    bool HasRayTracingTLAS() const override { return rt_tlas_ != nil; }

    bool UploadGlobalSDF(const FVioGlobalSDF& sdf) override {
        if (!initialized_ || !sdf.IsBuilt()) return false;
        const int rx = sdf.ResX(), ry = sdf.ResY(), rz = sdf.ResZ();
        const size_t total = static_cast<size_t>(rx) * static_cast<size_t>(ry) * static_cast<size_t>(rz);
        if (rx <= 0 || ry <= 0 || rz <= 0 || sdf.Voxels().size() < total) return false;
        @autoreleasepool {
            // Issue #72: Store GlobalSDF as MTLPixelFormatR16Float in Private VRAM (50% VRAM, 2x filter throughput)
            MTLTextureDescriptor* d = [[MTLTextureDescriptor alloc] init];
            d.textureType = MTLTextureType3D;
            d.pixelFormat = MTLPixelFormatR16Float;
            d.width = static_cast<NSUInteger>(rx);
            d.height = static_cast<NSUInteger>(ry);
            d.depth = static_cast<NSUInteger>(rz);
            d.mipmapLevelCount = 1;
            d.usage = MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModePrivate;
            id<MTLTexture> tex = [device_ newTextureWithDescriptor:d];
            if (!tex) return false;

            const size_t bytes = total * sizeof(__fp16);
            id<MTLBuffer> staging = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!staging) return false;
            __fp16* dst = static_cast<__fp16*>([staging contents]);
            const float* src = sdf.Voxels().data();
            for (size_t i = 0; i < total; ++i) {
                dst[i] = static_cast<__fp16>(std::clamp(src[i], -60000.0f, 60000.0f));
            }
            const NSUInteger row_bytes = static_cast<NSUInteger>(rx) * sizeof(__fp16);
            const NSUInteger slice_bytes = row_bytes * static_cast<NSUInteger>(ry);
            id<MTLBlitCommandEncoder> blit = EnsurePendingUploadBlit(bytes);
            if (blit) {
                [blit copyFromBuffer:staging
                        sourceOffset:0
                   sourceBytesPerRow:row_bytes
                 sourceBytesPerImage:slice_bytes
                          sourceSize:MTLSizeMake(static_cast<NSUInteger>(rx), static_cast<NSUInteger>(ry), static_cast<NSUInteger>(rz))
                           toTexture:tex
                    destinationSlice:0
                    destinationLevel:0
                   destinationOrigin:MTLOriginMake(0, 0, 0)];
                TrackPendingStagingBuffer(staging, bytes);
            }
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, sdf_gpu_bytes_);
            sdf_gpu_bytes_ = static_cast<uint64_t>(bytes);
            allocated_gpu_bytes_ += sdf_gpu_bytes_;
            global_sdf_tex_ = tex;
            sdf_bounds_min_ = sdf.BoundsMin();
            sdf_bounds_max_ = sdf.BoundsMax();
            has_global_sdf_ = true;
            return true;
        }
    }

    bool EnsureProbeShTextures(int nx, int ny, int nz) {
        const size_t total = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
        const bool need_alloc = (!probe_sh_tex_[0] ||
                                 probe_sh_dims_[0] != nx || probe_sh_dims_[1] != ny || probe_sh_dims_[2] != nz);
        if (!need_alloc) return true;
        allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, probe_sh_gpu_bytes_);
        probe_sh_gpu_bytes_ = 0;
        MTLTextureDescriptor* d = [[MTLTextureDescriptor alloc] init];
        d.textureType = MTLTextureType3D;
        d.pixelFormat = MTLPixelFormatRGBA16Float;
        d.width = static_cast<NSUInteger>(nx);
        d.height = static_cast<NSUInteger>(ny);
        d.depth = static_cast<NSUInteger>(nz);
        d.mipmapLevelCount = 1;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        d.storageMode = MTLStorageModePrivate;
        for (int b = 0; b < 4; ++b) {
            probe_sh_tex_[b] = [device_ newTextureWithDescriptor:d];
            if (!probe_sh_tex_[b]) return false;
        }
        probe_sh_dims_[0] = nx;
        probe_sh_dims_[1] = ny;
        probe_sh_dims_[2] = nz;
        probe_sh_gpu_bytes_ = static_cast<uint64_t>(total) * 8ULL * 4ULL;
        allocated_gpu_bytes_ += probe_sh_gpu_bytes_;
        return true;
    }

    bool UploadSurfaceCacheProbes(const FVector& bounds_min,
                                  const FVector& bounds_max,
                                  int nx, int ny, int nz,
                                  const std::vector<FVioSHIrradiance>& probes,
                                  float sky_occ_strength = 0.85f) override {
        if (!initialized_ || nx <= 0 || ny <= 0 || nz <= 0) {
            surface_cache_u_.bounds_min[3] = 0.0f;
            return false;
        }
        const size_t total = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
        if (probes.size() < total) return false;
        @autoreleasepool {
            if (!EnsureProbeShTextures(nx, ny, nz)) return false;

            const size_t band_bytes = total * 4u * sizeof(__fp16);
            const size_t all_bytes = band_bytes * 4u;
            id<MTLBuffer> staging = [device_ newBufferWithLength:all_bytes options:MTLResourceStorageModeShared];
            if (!staging) return false;
            __fp16* base = static_cast<__fp16*>([staging contents]);
            for (int b = 0; b < 4; ++b) {
                __fp16* dst = base + static_cast<size_t>(b) * total * 4u;
                for (size_t i = 0; i < total; ++i) {
                    const auto& sh = probes[i].sh[b];
                    dst[i * 4u + 0u] = static_cast<__fp16>(sh[0]);
                    dst[i * 4u + 1u] = static_cast<__fp16>(sh[1]);
                    dst[i * 4u + 2u] = static_cast<__fp16>(sh[2]);
                    dst[i * 4u + 3u] = static_cast<__fp16>(sh[3]);
                }
            }
            const NSUInteger row_bytes = static_cast<NSUInteger>(nx) * 8u;
            const NSUInteger slice_bytes = row_bytes * static_cast<NSUInteger>(ny);
            id<MTLBlitCommandEncoder> blit = EnsurePendingUploadBlit(all_bytes);
            if (blit) {
                for (int b = 0; b < 4; ++b) {
                    [blit copyFromBuffer:staging
                            sourceOffset:static_cast<NSUInteger>(b) * band_bytes
                       sourceBytesPerRow:row_bytes
                     sourceBytesPerImage:slice_bytes
                              sourceSize:MTLSizeMake(static_cast<NSUInteger>(nx), static_cast<NSUInteger>(ny), static_cast<NSUInteger>(nz))
                               toTexture:probe_sh_tex_[b]
                        destinationSlice:0
                        destinationLevel:0
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                }
                TrackPendingStagingBuffer(staging, all_bytes);
            }

            surface_cache_u_.bounds_min[0] = static_cast<float>(bounds_min.X);
            surface_cache_u_.bounds_min[1] = static_cast<float>(bounds_min.Y);
            surface_cache_u_.bounds_min[2] = static_cast<float>(bounds_min.Z);
            surface_cache_u_.bounds_min[3] = 1.0f;
            surface_cache_u_.bounds_max[0] = static_cast<float>(bounds_max.X);
            surface_cache_u_.bounds_max[1] = static_cast<float>(bounds_max.Y);
            surface_cache_u_.bounds_max[2] = static_cast<float>(bounds_max.Z);
            surface_cache_u_.bounds_max[3] = std::clamp(sky_occ_strength, 0.0f, 1.0f);
            surface_cache_u_.grid_dims[0] = static_cast<uint32_t>(nx);
            surface_cache_u_.grid_dims[1] = static_cast<uint32_t>(ny);
            surface_cache_u_.grid_dims[2] = static_cast<uint32_t>(nz);
            surface_cache_u_.grid_dims[3] = static_cast<uint32_t>(total);
            return true;
        }
    }

    bool UploadMpcUniforms(const GpuMpcUniforms& mpc) override {
        if (!initialized_) return false;
        mpc_uniforms_ = mpc;
        if (mpc_uniforms_buf_) {
            std::memcpy([mpc_uniforms_buf_ contents], &mpc_uniforms_, sizeof(mpc_uniforms_));
        }
        return true;
    }

    bool UploadRuntimeVirtualTexture(const uint32_t* page_table_rgba8,
                                     uint32_t pt_w, uint32_t pt_h,
                                     const uint8_t* phys_atlas_rgba8,
                                     uint32_t atlas_w, uint32_t atlas_h,
                                     const GpuRvtUniforms& rvt_u) override {
        if (!initialized_ || !device_ || !page_table_rgba8 || !phys_atlas_rgba8 ||
            pt_w == 0u || pt_h == 0u || atlas_w == 0u || atlas_h == 0u) {
            return false;
        }
        @autoreleasepool {
            if (!rvt_page_table_tex_ || rvt_page_table_tex_.width != pt_w || rvt_page_table_tex_.height != pt_h) {
                MTLTextureDescriptor* ptd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Uint
                                                                                               width:pt_w height:pt_h mipmapped:NO];
                ptd.usage = MTLTextureUsageShaderRead;
                ptd.storageMode = MTLStorageModeShared;
                rvt_page_table_tex_ = [device_ newTextureWithDescriptor:ptd];
            }
            if (!rvt_physical_atlas_tex_ || rvt_physical_atlas_tex_.width != atlas_w || rvt_physical_atlas_tex_.height != atlas_h) {
                MTLTextureDescriptor* atd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                               width:atlas_w height:atlas_h mipmapped:NO];
                atd.usage = MTLTextureUsageShaderRead;
                atd.storageMode = MTLStorageModeShared;
                rvt_physical_atlas_tex_ = [device_ newTextureWithDescriptor:atd];
            }
            if (!rvt_page_table_tex_ || !rvt_physical_atlas_tex_) return false;
            [rvt_page_table_tex_ replaceRegion:MTLRegionMake2D(0, 0, pt_w, pt_h)
                                   mipmapLevel:0
                                     withBytes:page_table_rgba8
                                   bytesPerRow:pt_w * 4u];
            [rvt_physical_atlas_tex_ replaceRegion:MTLRegionMake2D(0, 0, atlas_w, atlas_h)
                                       mipmapLevel:0
                                         withBytes:phys_atlas_rgba8
                                       bytesPerRow:atlas_w * 4u];
            rvt_u_ = rvt_u;
            return true;
        }
    }

    bool ConsumeVirtualTextureFeedback(std::vector<GpuVtFeedbackEntry>& out_entries) override {
        out_entries.clear();
        if (!initialized_ || !rvt_feedback_buf_ || !rvt_feedback_dispatched_) return false;
        EnsureFrame0Synced();
        const uint32_t* counts = static_cast<const uint32_t*>([rvt_feedback_buf_ contents]);
        for (uint32_t mip = 0u; mip < 4u; ++mip) {
            for (uint32_t ty = 0u; ty < 8u; ++ty) {
                for (uint32_t tx = 0u; tx < 8u; ++tx) {
                    uint32_t c = counts[mip * 64u + ty * 8u + tx];
                    if (c > 0u) {
                        out_entries.push_back({mip, tx, ty, c});
                    }
                }
            }
        }
        return !out_entries.empty();
    }

    bool UploadPointShadowInfo(const GpuPointShadowInfo& info,
                               const GpuPointShadowFaceMatrices& mats) override {
        if (!initialized_) return false;
        point_shadow_info_ = info;
        point_shadow_mats_ = mats;
        const uint32_t cnt = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.f, info.near_far_cnt[2])), 4u);
        if (cnt > 0u && !point_shadow_cube_tex_) {
            @autoreleasepool {
                MTLTextureDescriptor* ptd = [[MTLTextureDescriptor alloc] init];
                ptd.textureType = MTLTextureTypeCubeArray;
                ptd.pixelFormat = MTLPixelFormatDepth32Float;
                ptd.width = 512;
                ptd.height = 512;
                ptd.arrayLength = 4;
                ptd.mipmapLevelCount = 1;
                ptd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                ptd.storageMode = MTLStorageModePrivate;
                point_shadow_cube_tex_ = [device_ newTextureWithDescriptor:ptd];
                if (point_shadow_cube_tex_) {
                    point_shadow_gpu_bytes_ = 512ULL * 512ULL * 4ULL * 6ULL * 4ULL;
                    allocated_gpu_bytes_ += point_shadow_gpu_bytes_;
                }
            }
        }
        return true;
    }

    bool UpdateDynamicGIProbes(const GpuFrameConstants& frame,
                               const FVector& bounds_min,
                               const FVector& bounds_max,
                               int nx, int ny, int nz,
                               std::vector<FVioSHIrradiance>* out_probes) override {
        if (!initialized_ || !sdf_gi_probe_pso_ || nx <= 0 || ny <= 0 || nz <= 0) return false;
        const uint32_t total = static_cast<uint32_t>(nx * ny * nz);
        const size_t bytes = static_cast<size_t>(total) * 4u * 4u * sizeof(float);
        @autoreleasepool {
            FlushPendingUploads(false);
            if (!EnsureProbeShTextures(nx, ny, nz)) return false;
            if (!gi_probes_buf_ || gi_probes_buf_.length < std::max<size_t>(bytes, 64u)) {
                gi_probes_buf_ = [device_ newBufferWithLength:std::max<size_t>(bytes, 64u) options:MTLResourceStorageModeShared];
            }
            if (!gi_probes_buf_) return false;
            id<MTLBuffer> frameBuf = [device_ newBufferWithBytes:&frame length:sizeof(frame) options:MTLResourceStorageModeShared];
            if (!frameBuf) return false;

            SdfGiUniformsGpu gi_u{};
            gi_u.bounds_min[0] = static_cast<float>(sdf_bounds_min_.X);
            gi_u.bounds_min[1] = static_cast<float>(sdf_bounds_min_.Y);
            gi_u.bounds_min[2] = static_cast<float>(sdf_bounds_min_.Z);
            gi_u.bounds_min[3] = has_global_sdf_ ? 1.0f : 0.0f;
            gi_u.bounds_max[0] = static_cast<float>(sdf_bounds_max_.X);
            gi_u.bounds_max[1] = static_cast<float>(sdf_bounds_max_.Y);
            gi_u.bounds_max[2] = static_cast<float>(sdf_bounds_max_.Z);
            // Issue #68: Only write CPU readback buffer when caller explicitly requests out_probes!
            gi_u.bounds_max[3] = (out_probes != nullptr) ? 1.0f : 0.0f;
            gi_u.probe_bounds_min[0] = static_cast<float>(bounds_min.X);
            gi_u.probe_bounds_min[1] = static_cast<float>(bounds_min.Y);
            gi_u.probe_bounds_min[2] = static_cast<float>(bounds_min.Z);
            gi_u.probe_bounds_max[0] = static_cast<float>(bounds_max.X);
            gi_u.probe_bounds_max[1] = static_cast<float>(bounds_max.Y);
            gi_u.probe_bounds_max[2] = static_cast<float>(bounds_max.Z);
            gi_u.grid_dims[0] = static_cast<uint32_t>(nx);
            gi_u.grid_dims[1] = static_cast<uint32_t>(ny);
            gi_u.grid_dims[2] = static_cast<uint32_t>(nz);
            gi_u.grid_dims[3] = total;

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
            [cenc setComputePipelineState:sdf_gi_probe_pso_];
            [cenc setBuffer:frameBuf offset:0 atIndex:0];
            [cenc setBytes:&gi_u length:sizeof(gi_u) atIndex:1];
            [cenc setTexture:(global_sdf_tex_ ? global_sdf_tex_ : dummy_sdf_tex_) atIndex:0];
            [cenc setTexture:probe_sh_tex_[0] atIndex:1];
            [cenc setTexture:probe_sh_tex_[1] atIndex:2];
            [cenc setTexture:probe_sh_tex_[2] atIndex:3];
            [cenc setTexture:probe_sh_tex_[3] atIndex:4];
            [cenc setSamplerState:clamp_linear_sampler_ atIndex:0];
            [cenc setBuffer:gi_probes_buf_ offset:0 atIndex:2];
            NSUInteger tg = std::min<NSUInteger>(sdf_gi_probe_pso_.maxTotalThreadsPerThreadgroup, 64);
            [cenc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [cenc endEncoding];
            [cb commit];

            surface_cache_u_.bounds_min[0] = static_cast<float>(bounds_min.X);
            surface_cache_u_.bounds_min[1] = static_cast<float>(bounds_min.Y);
            surface_cache_u_.bounds_min[2] = static_cast<float>(bounds_min.Z);
            surface_cache_u_.bounds_min[3] = 1.0f;
            surface_cache_u_.bounds_max[0] = static_cast<float>(bounds_max.X);
            surface_cache_u_.bounds_max[1] = static_cast<float>(bounds_max.Y);
            surface_cache_u_.bounds_max[2] = static_cast<float>(bounds_max.Z);
            surface_cache_u_.bounds_max[3] = 0.85f;
            surface_cache_u_.grid_dims[0] = static_cast<uint32_t>(nx);
            surface_cache_u_.grid_dims[1] = static_cast<uint32_t>(ny);
            surface_cache_u_.grid_dims[2] = static_cast<uint32_t>(nz);
            surface_cache_u_.grid_dims[3] = total;

            if (out_probes) {
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError && cb.error) {
                    std::fprintf(stderr, "LogOooMetal: Error: Metal command buffer error: %s\n",
                                 cb.error.localizedDescription ? cb.error.localizedDescription.UTF8String : "unknown");
                }
                out_probes->resize(total);
                std::memcpy(out_probes->data(), [gi_probes_buf_ contents], bytes);
            }
            return true;
        }
    }

    bool SupportsMeshShaders() const override {
        return initialized_ && !is_paravirtual_ && supports_metal3_ && (meshlet_pbr_pso_ != nil);
    }

    bool HasMeshletMesh(const Uuid7& mesh_id) const override {
        return meshlet_cache_.find(mesh_id) != meshlet_cache_.end();
    }

    // Issue #62: Full-payload cryptographic BLAKE3 hash (eliminates sparse FNV-1a aliasing!)
    static std::string HashMeshPayload(const void* vdata, size_t vbytes, const void* idata, size_t ibytes,
                                       uint32_t vcount, uint32_t icount, bool use16) {
        const std::string vh = DerivedDataCache::ComputeKey("mv", vdata ? vdata : "", vbytes, vcount);
        const std::string ih = DerivedDataCache::ComputeKey("mi", idata ? idata : "", ibytes,
                                                            (icount << 1u) | (use16 ? 1u : 0u));
        std::string combined;
        combined.reserve(vh.size() + ih.size() + 32u);
        combined.append(vh);
        combined.push_back(':');
        combined.append(ih);
        return DerivedDataCache::ComputeKey("mesh_dedup_v2", combined.data(), combined.size(), 1u);
    }

    // Issue #68: Batched async staging uploader (eliminates per-resource [cb waitUntilCompleted] stalls)
    id<MTLBlitCommandEncoder> EnsurePendingUploadBlit(size_t incoming_bytes) {
        constexpr size_t kAutoFlushThreshold = 64u * 1024u * 1024u;
        if (pending_upload_blit_ && (pending_upload_bytes_ + incoming_bytes) > kAutoFlushThreshold) {
            FlushPendingUploads(false);
        }
        if (!pending_upload_cb_) {
            pending_upload_cb_ = [queue_ commandBuffer];
            pending_upload_blit_ = [pending_upload_cb_ blitCommandEncoder];
            pending_upload_bytes_ = 0u;
        }
        return pending_upload_blit_;
    }

    void TrackPendingStagingBuffer(id<MTLBuffer> staging, size_t bytes) {
        if (staging) {
            pending_upload_staging_.push_back(staging);
            pending_upload_bytes_ += bytes;
        }
    }

    void FlushPendingUploads(bool wait = false) {
        if (!pending_upload_cb_) return;
        if (pending_upload_blit_) {
            [pending_upload_blit_ endEncoding];
            pending_upload_blit_ = nil;
        }
        id<MTLCommandBuffer> cb = pending_upload_cb_;
        pending_upload_cb_ = nil;
        pending_upload_bytes_ = 0u;
        auto keepalive = std::make_shared<std::vector<id<MTLBuffer>>>(std::move(pending_upload_staging_));
        auto tex_keepalive = std::make_shared<std::vector<id<MTLTexture>>>(std::move(pending_upload_tex_keepalive_));
        pending_upload_staging_.clear();
        pending_upload_tex_keepalive_.clear();
        [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
            keepalive->clear();
            tex_keepalive->clear();
        }];
        [cb commit];
        if (wait) {
            [cb waitUntilCompleted];
        }
    }

    void ReapDeferredTextures() {
        const uint64_t done = completed_frame_seq_.load(std::memory_order_acquire);
        while (!deferred_release_textures_.empty() && deferred_release_textures_.front().first <= done) {
            deferred_release_textures_.pop_front();
        }
    }

    static bool GetMetalFormatBlockInfo(MTLPixelFormat fmt, int& out_bw, int& out_bh, size_t& out_bbytes) {
        switch (fmt) {
            case MTLPixelFormatBC1_RGBA:
            case MTLPixelFormatBC1_RGBA_sRGB:
            case MTLPixelFormatBC4_RUnorm:
                out_bw = 4; out_bh = 4; out_bbytes = 8u; return true;
            case MTLPixelFormatBC3_RGBA:
            case MTLPixelFormatBC3_RGBA_sRGB:
            case MTLPixelFormatBC5_RGUnorm:
            case MTLPixelFormatBC7_RGBAUnorm:
            case MTLPixelFormatBC7_RGBAUnorm_sRGB:
            case MTLPixelFormatASTC_4x4_LDR:
            case MTLPixelFormatASTC_4x4_sRGB:
                out_bw = 4; out_bh = 4; out_bbytes = 16u; return true;
            case MTLPixelFormatASTC_6x6_LDR:
            case MTLPixelFormatASTC_6x6_sRGB:
                out_bw = 6; out_bh = 6; out_bbytes = 16u; return true;
            case MTLPixelFormatASTC_8x8_LDR:
            case MTLPixelFormatASTC_8x8_sRGB:
                out_bw = 8; out_bh = 8; out_bbytes = 16u; return true;
            default:
                out_bw = 1; out_bh = 1; out_bbytes = 4u; return false;
        }
    }

    static uint64_t ComputeMetalTextureMipChainBytes(MTLPixelFormat fmt, NSUInteger w, NSUInteger h, NSUInteger mips) {
        int bw = 1, bh = 1;
        size_t bbytes = 4u;
        const bool is_comp = GetMetalFormatBlockInfo(fmt, bw, bh, bbytes);
        uint64_t total = 0u;
        for (NSUInteger m = 0u; m < mips; ++m) {
            const NSUInteger mw = std::max<NSUInteger>(1u, w >> m);
            const NSUInteger mh = std::max<NSUInteger>(1u, h >> m);
            if (is_comp) {
                const uint64_t bc = (static_cast<uint64_t>(mw) + static_cast<uint64_t>(bw) - 1u) / static_cast<uint64_t>(bw);
                const uint64_t br = (static_cast<uint64_t>(mh) + static_cast<uint64_t>(bh) - 1u) / static_cast<uint64_t>(bh);
                total += bc * br * static_cast<uint64_t>(bbytes);
            } else {
                total += static_cast<uint64_t>(mw) * static_cast<uint64_t>(mh) * 4ULL;
            }
        }
        return total;
    }

    // Upload buffers >= 64 KB into MTLResourceStorageModePrivate via batched async blit staging
    id<MTLBuffer> MakeGpuBuffer(const void* data, size_t bytes) {
        if (!data || bytes == 0u) return nil;
        if (bytes < 65536u) {
            return [device_ newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        }
        id<MTLBuffer> dst = [device_ newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!dst) return [device_ newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> staging = [device_ newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        if (!staging) return nil;
        id<MTLBlitCommandEncoder> blit = EnsurePendingUploadBlit(bytes);
        if (blit) {
            [blit copyFromBuffer:staging sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
            TrackPendingStagingBuffer(staging, bytes);
            return dst;
        }
        return [device_ newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
    }

    bool UploadMeshletMesh(const Uuid7& mesh_id, const FVioMeshletMesh& mm) override {
        if (!initialized_ || !mesh_id.IsValid() || mm.meshlets.empty() || mm.lod_positions.empty()) return false;
        @autoreleasepool {
            const size_t nv = mm.lod_positions.size();
            std::vector<GpuVertex> verts(nv);
            const bool has_cols = (mm.lod_colors.size() >= nv);
            for (size_t i = 0; i < nv; ++i) {
                auto& g = verts[i];
                g.pos[0] = mm.lod_positions[i].X;
                g.pos[1] = mm.lod_positions[i].Y;
                g.pos[2] = mm.lod_positions[i].Z;
                g.u = (i < mm.lod_uvs.size()) ? mm.lod_uvs[i].X : 0.f;
                g.v = (i < mm.lod_uvs.size()) ? mm.lod_uvs[i].Y : 0.f;
                g.normal[0] = PackSNorm16((i < mm.lod_normals.size()) ? mm.lod_normals[i].X : 0.f);
                g.normal[1] = PackSNorm16((i < mm.lod_normals.size()) ? mm.lod_normals[i].Y : 0.f);
                g.normal[2] = PackSNorm16((i < mm.lod_normals.size()) ? mm.lod_normals[i].Z : 1.f);
                g.normal[3] = 0;
                if (has_cols) {
                    const FColor& c = mm.lod_colors[i];
                    g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                } else {
                    g.color[0] = g.color[1] = g.color[2] = g.color[3] = 255u;
                }
            }
            auto& entry = meshlet_cache_[mesh_id];
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, entry.gpu_bytes);
            if (visbuf_pool_map_.erase(mesh_id) > 0u) {
            visbuf_pool_stale_erases_++;
        } // Re-append on next VisBuf frame if geometry changed
            size_t vb_sz = verts.size() * sizeof(GpuVertex);
            size_t mb_sz = mm.meshlets.size() * sizeof(FVioMeshlet);
            size_t gb_sz = std::max<size_t>(1, mm.groups.size()) * sizeof(FVioMeshletGroup);
            size_t mv_sz = std::max<size_t>(1, mm.meshlet_vertices.size()) * sizeof(uint32_t);
            size_t mt_sz = std::max<size_t>(1, mm.meshlet_triangles.size()) * sizeof(uint8_t);
            FVioMeshletGroup dummy_grp{};
            entry.vbuf = MakeGpuBuffer(verts.data(), vb_sz);
            entry.meshlet_buf = MakeGpuBuffer(mm.meshlets.data(), mb_sz);
            entry.group_buf = MakeGpuBuffer(mm.groups.empty() ? &dummy_grp : mm.groups.data(), gb_sz);
            entry.meshlet_vert_buf = MakeGpuBuffer(mm.meshlet_vertices.data(), mv_sz);
            entry.meshlet_tri_buf = MakeGpuBuffer(mm.meshlet_triangles.data(), mt_sz);
            entry.vert_count = static_cast<uint32_t>(nv);
            entry.meshlet_count = static_cast<uint32_t>(mm.meshlets.size());
            entry.group_count = static_cast<uint32_t>(mm.groups.size());
            entry.meshlet_vert_count = static_cast<uint32_t>(mm.meshlet_vertices.size());
            entry.meshlet_tri_count = static_cast<uint32_t>(mm.meshlet_triangles.size());
            entry.gpu_bytes = vb_sz + mb_sz + gb_sz + mv_sz + mt_sz;
            // Compute tight object-level bounding sphere for watertight LOD DAG cut
            FVector3f bmin = mm.lod_positions[0], bmax = mm.lod_positions[0];
            for (size_t i = 1; i < nv; ++i) {
                const auto& p = mm.lod_positions[i];
                if (p.X < bmin.X) bmin.X = p.X; if (p.X > bmax.X) bmax.X = p.X;
                if (p.Y < bmin.Y) bmin.Y = p.Y; if (p.Y > bmax.Y) bmax.Y = p.Y;
                if (p.Z < bmin.Z) bmin.Z = p.Z; if (p.Z > bmax.Z) bmax.Z = p.Z;
            }
            const float cx = 0.5f * (bmin.X + bmax.X);
            const float cy = 0.5f * (bmin.Y + bmax.Y);
            const float cz = 0.5f * (bmin.Z + bmax.Z);
            float max_r2 = 0.f;
            for (size_t i = 0; i < nv; ++i) {
                const float dx = mm.lod_positions[i].X - cx;
                const float dy = mm.lod_positions[i].Y - cy;
                const float dz = mm.lod_positions[i].Z - cz;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > max_r2) max_r2 = d2;
            }
            entry.local_bound_center[0] = cx;
            entry.local_bound_center[1] = cy;
            entry.local_bound_center[2] = cz;
            entry.local_bound_radius = std::sqrt(max_r2);
            // Compute conservative LOD sphere enclosing all meshlet & group bounds + per-LOD cut bounds
            float lod_r = entry.local_bound_radius;
            entry.lod_count = std::max(1u, std::min(mm.lod_count, CachedMeshletMesh::kMaxMeshletLods));
            entry.has_untracked_lod = false;
            for (uint32_t li = 0u; li < CachedMeshletMesh::kMaxMeshletLods; ++li) {
                entry.lod_meshlet_counts[li] = 0u;
                entry.lod_min_err[li] = 1e30f;
                entry.lod_max_parent_err[li] = 0.f;
            }
            for (const FVioMeshletGroup& g : mm.groups) {
                const float dx = g.parent_bound_center[0] - cx;
                const float dy = g.parent_bound_center[1] - cy;
                const float dz = g.parent_bound_center[2] - cz;
                lod_r = std::max(lod_r, std::sqrt(dx * dx + dy * dy + dz * dz) + g.parent_bound_radius);
            }
            for (const FVioMeshlet& m : mm.meshlets) {
                const float dx = m.bound_center[0] - cx;
                const float dy = m.bound_center[1] - cy;
                const float dz = m.bound_center[2] - cz;
                lod_r = std::max(lod_r, std::sqrt(dx * dx + dy * dy + dz * dz) + m.bound_radius);
                if (m.lod_level >= CachedMeshletMesh::kMaxMeshletLods) {
                    entry.has_untracked_lod = true;
                } else {
                    const uint32_t li = static_cast<uint32_t>(m.lod_level);
                    entry.lod_meshlet_counts[li]++;
                    entry.lod_count = std::max(entry.lod_count, li + 1u);
                    float g_err = m.lod_error;
                    float p_err = m.parent_error;
                    if (!mm.groups.empty() && m.group_id < mm.groups.size()) {
                        g_err = mm.groups[m.group_id].group_error;
                        p_err = mm.groups[m.group_id].parent_error;
                    }
                    entry.lod_min_err[li] = std::min(entry.lod_min_err[li], g_err);
                    entry.lod_max_parent_err[li] = std::max(entry.lod_max_parent_err[li], p_err);
                }
            }
            entry.lod_bound_radius = lod_r;
            allocated_gpu_bytes_ += entry.gpu_bytes;
            return entry.vbuf != nil && entry.meshlet_buf != nil;
        }
    }

    void ReleaseStaticDedupRef(const std::string& dedup_key) {
        if (dedup_key.empty()) return;
        auto dit = dedup_static_cache_.find(dedup_key);
        if (dit != dedup_static_cache_.end()) {
            if (dit->second.ref_count > 1u) {
                dit->second.ref_count--;
            } else {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, dit->second.gpu_bytes);
                dedup_static_cache_.erase(dit);
            }
        }
    }

    void ReleaseSkinDedupRef(const std::string& dedup_key) {
        if (dedup_key.empty()) return;
        auto dit = dedup_skin_cache_.find(dedup_key);
        if (dit != dedup_skin_cache_.end()) {
            if (dit->second.ref_count > 1u) {
                dit->second.ref_count--;
            } else {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, dit->second.gpu_bytes);
                dedup_skin_cache_.erase(dit);
            }
        }
    }

    bool HasStaticMesh(const Uuid7& mesh_id, uint64_t revision) const override {
        auto it = mesh_cache_.find(mesh_id);
        return it != mesh_cache_.end() && it->second.vbuf && it->second.ibuf && it->second.revision == revision;
    }

    bool UploadStaticMesh(const Uuid7& mesh_id, const GpuVertex* vertices, uint32_t vertex_count,
                          const uint32_t* indices, uint32_t index_count, uint64_t revision) override {
        if (!initialized_ || !vertices || vertex_count == 0 || !indices || index_count < 3) return false;
        @autoreleasepool {
            auto& entry = mesh_cache_[mesh_id];
            if (!entry.dedup_key.empty()) {
                ReleaseStaticDedupRef(entry.dedup_key);
                entry.dedup_key.clear();
            } else if (entry.gpu_bytes > 0u) {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, entry.gpu_bytes);
            }
            entry.gpu_bytes = 0u;
            FBox local_bb{};
            for (uint32_t vi = 0; vi < vertex_count; ++vi) {
                ExpandBoxPointMtl(local_bb, FVector(vertices[vi].pos[0], vertices[vi].pos[1], vertices[vi].pos[2]));
            }
            entry.local_bounds = local_bb;

            const bool use16 = (vertex_count <= 65535u);
            std::vector<uint16_t> idx16;
            const void* idx_ptr = indices;
            size_t ibytes = sizeof(uint32_t) * index_count;
            if (use16) {
                idx16.resize(index_count);
                for (uint32_t i = 0; i < index_count; ++i) {
                    idx16[i] = static_cast<uint16_t>(indices[i]);
                }
                idx_ptr = idx16.data();
                ibytes = sizeof(uint16_t) * index_count;
            }
            size_t vbytes = sizeof(GpuVertex) * vertex_count;
            const std::string payload_hash = HashMeshPayload(vertices, vbytes, idx_ptr, ibytes, vertex_count, index_count, use16);
            auto dit = dedup_static_cache_.find(payload_hash);
            if (dit != dedup_static_cache_.end() &&
                dit->second.vcount == vertex_count && dit->second.icount == index_count &&
                dit->second.use_16bit_indices == use16 &&
                dit->second.vbuf && dit->second.ibuf) {
                dit->second.ref_count++;
                entry.vbuf = dit->second.vbuf;
                entry.ibuf = dit->second.ibuf;
                entry.vcount = vertex_count;
                entry.icount = index_count;
                entry.revision = revision;
                entry.use_16bit_indices = use16;
                entry.is_skinned_inst = false;
                entry.dedup_key = payload_hash;
                entry.gpu_bytes = 0u;
                return true;
            }

            if (vbytes + ibytes >= 65536u) {
                id<MTLBuffer> dv = [device_ newBufferWithLength:vbytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> di = [device_ newBufferWithLength:ibytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> sv = [device_ newBufferWithBytes:vertices length:vbytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> si = [device_ newBufferWithBytes:idx_ptr length:ibytes options:MTLResourceStorageModeShared];
                id<MTLBlitCommandEncoder> blit = (dv && di && sv && si) ? EnsurePendingUploadBlit(vbytes + ibytes) : nil;
                if (blit) {
                    [blit copyFromBuffer:sv sourceOffset:0 toBuffer:dv destinationOffset:0 size:vbytes];
                    [blit copyFromBuffer:si sourceOffset:0 toBuffer:di destinationOffset:0 size:ibytes];
                    TrackPendingStagingBuffer(sv, vbytes);
                    TrackPendingStagingBuffer(si, ibytes);
                    entry.vbuf = dv;
                    entry.ibuf = di;
                } else {
                    entry.vbuf = [device_ newBufferWithBytes:vertices length:vbytes options:MTLResourceStorageModeShared];
                    entry.ibuf = [device_ newBufferWithBytes:idx_ptr length:ibytes options:MTLResourceStorageModeShared];
                }
            } else {
                entry.vbuf = [device_ newBufferWithBytes:vertices length:vbytes options:MTLResourceStorageModeShared];
                entry.ibuf = [device_ newBufferWithBytes:idx_ptr length:ibytes options:MTLResourceStorageModeShared];
            }
            entry.vcount = vertex_count;
            entry.icount = index_count;
            entry.revision = revision;
            entry.use_16bit_indices = use16;
            entry.is_skinned_inst = false;
            const uint64_t bytes_alloc = static_cast<uint64_t>(vbytes + ibytes);
            entry.gpu_bytes = bytes_alloc;
            allocated_gpu_bytes_ += bytes_alloc;
            if (entry.vbuf && entry.ibuf) {
                dedup_static_cache_[payload_hash] = DedupStaticEntry{entry.vbuf, entry.ibuf, vertex_count, index_count, use16, 1u, bytes_alloc};
                entry.dedup_key = payload_hash;
            }
            return entry.vbuf != nil && entry.ibuf != nil;
        }
    }

    bool HasSkinnedAsset(const Uuid7& asset_id) const override {
        auto it = skin_asset_cache_.find(asset_id);
        return it != skin_asset_cache_.end() && it->second.base_vbuf && it->second.ibuf;
    }

    bool UploadSkinnedAsset(const Uuid7& asset_id, const GpuSkinVertex* base_verts, uint32_t vertex_count,
                            const uint32_t* indices, uint32_t index_count) override {
        if (!initialized_ || !base_verts || vertex_count == 0 || !indices || index_count < 3) return false;
        @autoreleasepool {
            auto& entry = skin_asset_cache_[asset_id];
            if (!entry.dedup_key.empty()) {
                ReleaseSkinDedupRef(entry.dedup_key);
                entry.dedup_key.clear();
            } else if (entry.gpu_bytes > 0u) {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, entry.gpu_bytes);
            }
            entry.gpu_bytes = 0u;
            FBox local_bb{};
            for (uint32_t vi = 0; vi < vertex_count; ++vi) {
                ExpandBoxPointMtl(local_bb, FVector(base_verts[vi].pos[0], base_verts[vi].pos[1], base_verts[vi].pos[2]));
            }
            entry.local_bounds = local_bb;

            const bool use16 = (vertex_count <= 65535u);
            std::vector<uint16_t> idx16;
            const void* idx_ptr = indices;
            size_t ibytes = sizeof(uint32_t) * index_count;
            if (use16) {
                idx16.resize(index_count);
                for (uint32_t i = 0; i < index_count; ++i) {
                    idx16[i] = static_cast<uint16_t>(indices[i]);
                }
                idx_ptr = idx16.data();
                ibytes = sizeof(uint16_t) * index_count;
            }
            size_t vbytes = sizeof(GpuSkinVertex) * vertex_count;
            const std::string payload_hash = HashMeshPayload(base_verts, vbytes, idx_ptr, ibytes, vertex_count, index_count, use16);
            auto dit = dedup_skin_cache_.find(payload_hash);
            if (dit != dedup_skin_cache_.end() &&
                dit->second.vcount == vertex_count && dit->second.icount == index_count &&
                dit->second.use_16bit_indices == use16 &&
                dit->second.base_vbuf && dit->second.ibuf) {
                dit->second.ref_count++;
                entry.base_vbuf = dit->second.base_vbuf;
                entry.ibuf = dit->second.ibuf;
                entry.vcount = vertex_count;
                entry.icount = index_count;
                entry.use_16bit_indices = use16;
                entry.upload_revision++;
                entry.dedup_key = payload_hash;
                entry.gpu_bytes = 0u;
                return true;
            }
            if (vbytes + ibytes >= 65536u) {
                id<MTLBuffer> dv = [device_ newBufferWithLength:vbytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> di = [device_ newBufferWithLength:ibytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> sv = [device_ newBufferWithBytes:base_verts length:vbytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> si = [device_ newBufferWithBytes:idx_ptr length:ibytes options:MTLResourceStorageModeShared];
                id<MTLBlitCommandEncoder> blit = (dv && di && sv && si) ? EnsurePendingUploadBlit(vbytes + ibytes) : nil;
                if (blit) {
                    [blit copyFromBuffer:sv sourceOffset:0 toBuffer:dv destinationOffset:0 size:vbytes];
                    [blit copyFromBuffer:si sourceOffset:0 toBuffer:di destinationOffset:0 size:ibytes];
                    TrackPendingStagingBuffer(sv, vbytes);
                    TrackPendingStagingBuffer(si, ibytes);
                    entry.base_vbuf = dv;
                    entry.ibuf = di;
                } else {
                    entry.base_vbuf = [device_ newBufferWithBytes:base_verts length:vbytes options:MTLResourceStorageModeShared];
                    entry.ibuf = [device_ newBufferWithBytes:idx_ptr length:ibytes options:MTLResourceStorageModeShared];
                }
            } else {
                entry.base_vbuf = [device_ newBufferWithBytes:base_verts length:vbytes options:MTLResourceStorageModeShared];
                entry.ibuf = [device_ newBufferWithBytes:idx_ptr length:ibytes options:MTLResourceStorageModeShared];
            }
            entry.vcount = vertex_count;
            entry.icount = index_count;
            entry.use_16bit_indices = use16;
            entry.upload_revision++;
            const uint64_t bytes_alloc = static_cast<uint64_t>(vbytes + ibytes);
            entry.gpu_bytes = bytes_alloc;
            allocated_gpu_bytes_ += bytes_alloc;
            if (entry.base_vbuf && entry.ibuf) {
                dedup_skin_cache_[payload_hash] = DedupSkinEntry{entry.base_vbuf, entry.ibuf, vertex_count, index_count, use16, 1u, bytes_alloc};
                entry.dedup_key = payload_hash;
            }
            return entry.base_vbuf != nil && entry.ibuf != nil;
        }
    }

    // Issue #62: Complete GPU memory reclamation across static, skinned, dedup, meshlet, VisBuf, and RT BLAS caches
    void ReleaseMeshBuffer(const Uuid7& mesh_id) override {
        auto it = mesh_cache_.find(mesh_id);
        if (it != mesh_cache_.end()) {
            if (!it->second.dedup_key.empty()) {
                ReleaseStaticDedupRef(it->second.dedup_key);
            } else {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, it->second.gpu_bytes);
            }
            mesh_cache_.erase(it);
        }
        auto sit = skin_asset_cache_.find(mesh_id);
        if (sit != skin_asset_cache_.end()) {
            if (!sit->second.dedup_key.empty()) {
                ReleaseSkinDedupRef(sit->second.dedup_key);
            } else {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, sit->second.gpu_bytes);
            }
            skin_asset_cache_.erase(sit);
        }
        auto mlit = meshlet_cache_.find(mesh_id);
        if (mlit != meshlet_cache_.end()) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, mlit->second.gpu_bytes);
            meshlet_cache_.erase(mlit);
        }
        if (visbuf_pool_map_.erase(mesh_id) > 0u) {
            visbuf_pool_stale_erases_++;
        }
        auto bgit = rt_blas_gpu_bytes_.find(mesh_id);
        if (bgit != rt_blas_gpu_bytes_.end()) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, bgit->second);
            rt_blas_gpu_bytes_.erase(bgit);
        }
        rt_blas_cache_.erase(mesh_id);
        rt_blas_tri_counts_.erase(mesh_id);
        for (auto sit2 = rt_submesh_blas_cache_.begin(); sit2 != rt_submesh_blas_cache_.end(); ) {
            if (sit2->first.mesh_id == mesh_id) {
                auto gb = rt_submesh_blas_gpu_bytes_.find(sit2->first);
                if (gb != rt_submesh_blas_gpu_bytes_.end()) {
                    allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, gb->second);
                    rt_submesh_blas_gpu_bytes_.erase(gb);
                }
                sit2 = rt_submesh_blas_cache_.erase(sit2);
            } else {
                ++sit2;
            }
        }
        persistent_scene_slots_.erase(mesh_id);
    }

    bool UploadTextureRGBA8(const Uuid7& texture_id, int width, int height, const uint8_t* rgba8) override {
        return UploadTextureRGBA8Ex(texture_id, width, height, rgba8, false);
    }

    // Issues #68 & #72: Batched async staging + hardware _sRGB format selection
    bool UploadTextureRGBA8Ex(const Uuid7& texture_id, int width, int height, const uint8_t* rgba8, bool is_srgb) override {
        if (!initialized_ || !rgba8 || width <= 0 || height <= 0) return false;
        @autoreleasepool {
            BOOL wantMip = (width > 1 || height > 1) ? YES : NO;
            MTLPixelFormat pixFmt = is_srgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixFmt
                                                                                          width:static_cast<NSUInteger>(width)
                                                                                         height:static_cast<NSUInteger>(height)
                                                                                      mipmapped:wantMip];
            td.usage = MTLTextureUsageShaderRead;
            const NSUInteger bpr = static_cast<NSUInteger>(width) * 4u;
            const NSUInteger bpi = bpr * static_cast<NSUInteger>(height);
            id<MTLTexture> tex = nil;
            if (bpi >= 16384u) {
                td.storageMode = MTLStorageModePrivate;
                tex = [device_ newTextureWithDescriptor:td];
                id<MTLBuffer> staging = tex ? [device_ newBufferWithBytes:rgba8 length:bpi options:MTLResourceStorageModeShared] : nil;
                id<MTLBlitCommandEncoder> blit = (tex && staging) ? EnsurePendingUploadBlit(bpi) : nil;
                if (tex && staging && blit) {
                    [blit copyFromBuffer:staging
                            sourceOffset:0
                       sourceBytesPerRow:bpr
                     sourceBytesPerImage:bpi
                              sourceSize:MTLSizeMake(static_cast<NSUInteger>(width), static_cast<NSUInteger>(height), 1)
                               toTexture:tex
                        destinationSlice:0
                        destinationLevel:0
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                    if (wantMip && tex.mipmapLevelCount > 1) {
                        [blit generateMipmapsForTexture:tex];
                    }
                    TrackPendingStagingBuffer(staging, bpi);
                } else {
                    tex = nil;
                }
            }
            if (!tex) {
                td.storageMode = MTLStorageModeShared;
                tex = [device_ newTextureWithDescriptor:td];
                if (!tex) return false;
                [tex replaceRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(width), static_cast<NSUInteger>(height))
                       mipmapLevel:0 withBytes:rgba8 bytesPerRow:bpr];
                if (wantMip && tex.mipmapLevelCount > 1) {
                    id<MTLBlitCommandEncoder> blit = EnsurePendingUploadBlit(0u);
                    if (blit) [blit generateMipmapsForTexture:tex];
                }
            }
            uint64_t base_bytes = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4ULL;
            uint64_t total_bytes = wantMip ? (base_bytes * 4ULL / 3ULL) : base_bytes;
            auto old_it = texture_gpu_bytes_.find(texture_id);
            if (old_it != texture_gpu_bytes_.end()) allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, old_it->second);
            auto prev_tex_it = texture_cache_.find(texture_id);
            if (prev_tex_it != texture_cache_.end() && prev_tex_it->second) {
                deferred_release_textures_.emplace_back(submitted_frame_seq_, prev_tex_it->second);
            }
            texture_gpu_bytes_[texture_id] = total_bytes;
            allocated_gpu_bytes_ += total_bytes;
            texture_cache_[texture_id] = tex;
            if (is_srgb) srgb_textures_.insert(texture_id);
            else srgb_textures_.erase(texture_id);
            return true;
        }
    }

    bool UploadTextureCompressed(const Uuid7& texture_id, ECompressedTexFormat fmt,
                                 int width, int height, const std::vector<CompressedMipLevel>& mips) override {
        return UploadTextureCompressedEx(texture_id, fmt, width, height, mips, false);
    }

    // Issues #68 & #72: Batched async staging + hardware _sRGB compressed formats
    bool UploadTextureCompressedEx(const Uuid7& texture_id, ECompressedTexFormat fmt,
                                   int width, int height, const std::vector<CompressedMipLevel>& mips,
                                   bool is_srgb) override {
        if (!initialized_ || !texture_id.IsValid() || width <= 0 || height <= 0 || mips.empty()) return false;
        MTLPixelFormat mtl_fmt = MTLPixelFormatInvalid;
        bool effective_srgb = false;
        int bw = 4, bh = 4;
        size_t bbytes = 16;
        if (!GetCompressedFormatBlockInfo(fmt, bw, bh, bbytes)) return false;
        switch (fmt) {
            case ECompressedTexFormat::BC1_DXT1:
                mtl_fmt = is_srgb ? MTLPixelFormatBC1_RGBA_sRGB : MTLPixelFormatBC1_RGBA;
                effective_srgb = is_srgb;
                break;
            case ECompressedTexFormat::BC3_DXT5:
                mtl_fmt = is_srgb ? MTLPixelFormatBC3_RGBA_sRGB : MTLPixelFormatBC3_RGBA;
                effective_srgb = is_srgb;
                break;
            case ECompressedTexFormat::BC4_ATI1: mtl_fmt = MTLPixelFormatBC4_RUnorm; break;
            case ECompressedTexFormat::BC5_ATI2: mtl_fmt = MTLPixelFormatBC5_RGUnorm; break;
            case ECompressedTexFormat::BC7:
                mtl_fmt = is_srgb ? MTLPixelFormatBC7_RGBAUnorm_sRGB : MTLPixelFormatBC7_RGBAUnorm;
                effective_srgb = is_srgb;
                break;
            case ECompressedTexFormat::ASTC_4x4:
                mtl_fmt = is_srgb ? MTLPixelFormatASTC_4x4_sRGB : MTLPixelFormatASTC_4x4_LDR;
                effective_srgb = is_srgb;
                break;
            case ECompressedTexFormat::ASTC_6x6:
                mtl_fmt = is_srgb ? MTLPixelFormatASTC_6x6_sRGB : MTLPixelFormatASTC_6x6_LDR;
                effective_srgb = is_srgb;
                break;
            case ECompressedTexFormat::ASTC_8x8:
                mtl_fmt = is_srgb ? MTLPixelFormatASTC_8x8_sRGB : MTLPixelFormatASTC_8x8_LDR;
                effective_srgb = is_srgb;
                break;
            default: return false;
        }
        @autoreleasepool {
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mtl_fmt
                                                                                          width:static_cast<NSUInteger>(width)
                                                                                         height:static_cast<NSUInteger>(height)
                                                                                      mipmapped:(mips.size() > 1 ? YES : NO)];
            td.mipmapLevelCount = static_cast<NSUInteger>(mips.size());
            td.usage = MTLTextureUsageShaderRead;
            td.storageMode = MTLStorageModePrivate;
            id<MTLTexture> tex = [device_ newTextureWithDescriptor:td];

            struct MipCopy { size_t off; NSUInteger bpr; NSUInteger bpi; NSUInteger w; NSUInteger h; NSUInteger level; };
            std::vector<MipCopy> copies;
            copies.reserve(mips.size());
            size_t total_staging = 0u;
            uint64_t total_bytes = 0u;
            for (size_t level = 0; level < mips.size(); ++level) {
                const auto& m = mips[level];
                if (m.data.empty() || m.width <= 0 || m.height <= 0) continue;
                NSUInteger bcols = static_cast<NSUInteger>((m.width + bw - 1) / bw);
                NSUInteger brows = static_cast<NSUInteger>((m.height + bh - 1) / bh);
                NSUInteger bpr = bcols * static_cast<NSUInteger>(bbytes);
                NSUInteger bpi = bpr * brows;
                size_t alloc_sz = std::max<size_t>(bpi, m.data.size());
                total_staging = (total_staging + 15u) & ~static_cast<size_t>(15u);
                copies.push_back({total_staging, bpr, bpi, static_cast<NSUInteger>(m.width), static_cast<NSUInteger>(m.height), static_cast<NSUInteger>(level)});
                total_staging += alloc_sz;
                total_bytes += m.data.size();
            }

            id<MTLBuffer> staging = (tex && total_staging > 0u)
                ? [device_ newBufferWithLength:total_staging options:MTLResourceStorageModeShared]
                : nil;
            id<MTLBlitCommandEncoder> blit = (tex && staging && !copies.empty()) ? EnsurePendingUploadBlit(total_staging) : nil;
            if (tex && staging && blit && !copies.empty()) {
                uint8_t* dst_base = static_cast<uint8_t*>([staging contents]);
                for (const auto& cp : copies) {
                    const auto& m = mips[cp.level];
                    std::memcpy(dst_base + cp.off, m.data.data(), m.data.size());
                    if (cp.bpi > m.data.size()) {
                        std::memset(dst_base + cp.off + m.data.size(), 0, cp.bpi - m.data.size());
                    }
                    [blit copyFromBuffer:staging
                            sourceOffset:cp.off
                       sourceBytesPerRow:cp.bpr
                     sourceBytesPerImage:cp.bpi
                              sourceSize:MTLSizeMake(cp.w, cp.h, 1)
                               toTexture:tex
                        destinationSlice:0
                        destinationLevel:cp.level
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                }
                TrackPendingStagingBuffer(staging, total_staging);
            } else {
                td.storageMode = MTLStorageModeShared;
                tex = [device_ newTextureWithDescriptor:td];
                if (!tex) return false;
                for (size_t level = 0; level < mips.size(); ++level) {
                    const auto& m = mips[level];
                    NSUInteger bcols = static_cast<NSUInteger>((m.width + bw - 1) / bw);
                    NSUInteger bpr = bcols * static_cast<NSUInteger>(bbytes);
                    if (m.data.empty()) continue;
                    [tex replaceRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(m.width), static_cast<NSUInteger>(m.height))
                           mipmapLevel:static_cast<NSUInteger>(level)
                             withBytes:m.data.data()
                           bytesPerRow:bpr];
                }
            }
            auto old_it = texture_gpu_bytes_.find(texture_id);
            if (old_it != texture_gpu_bytes_.end()) allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, old_it->second);
            auto prev_tex_it = texture_cache_.find(texture_id);
            if (prev_tex_it != texture_cache_.end() && prev_tex_it->second) {
                deferred_release_textures_.emplace_back(submitted_frame_seq_, prev_tex_it->second);
            }
            texture_gpu_bytes_[texture_id] = total_bytes;
            allocated_gpu_bytes_ += total_bytes;
            texture_cache_[texture_id] = tex;
            if (effective_srgb) srgb_textures_.insert(texture_id);
            else srgb_textures_.erase(texture_id);
            return true;
        }
    }

    void ReleaseTexture(const Uuid7& texture_id) override {
        auto it = texture_cache_.find(texture_id);
        if (it != texture_cache_.end()) {
            if (it->second) {
                deferred_release_textures_.emplace_back(submitted_frame_seq_, it->second);
            }
            texture_cache_.erase(it);
        }
        srgb_textures_.erase(texture_id);
        auto bit = texture_gpu_bytes_.find(texture_id);
        if (bit != texture_gpu_bytes_.end()) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, bit->second);
            texture_gpu_bytes_.erase(bit);
        }
    }

    uint32_t GetTextureResidentMipCount(const Uuid7& texture_id) const override {
        auto it = texture_cache_.find(texture_id);
        if (it == texture_cache_.end() || !it->second) return 0u;
        return static_cast<uint32_t>(it->second.mipmapLevelCount);
    }

    bool TrimTextureTopMips(const Uuid7& texture_id, uint32_t drop_mip_levels,
                            uint64_t* out_new_gpu_bytes = nullptr) override {
        if (!initialized_ || !device_ || !queue_ || !texture_id.IsValid() || drop_mip_levels == 0u) return false;
        auto it = texture_cache_.find(texture_id);
        if (it == texture_cache_.end() || !it->second) return false;
        @autoreleasepool {
            id<MTLTexture> old_tex = it->second;
            const NSUInteger old_mips = old_tex.mipmapLevelCount;
            const NSUInteger old_w = old_tex.width;
            const NSUInteger old_h = old_tex.height;
            if (old_mips <= 1u) return false;

            int bw = 1, bh = 1;
            size_t bbytes = 4u;
            const bool is_comp = GetMetalFormatBlockInfo(old_tex.pixelFormat, bw, bh, bbytes);

            // Clamp drop_mip_levels so at least 1 mip >= 16x16 remains (and block-aligned base for compressed formats)
            uint32_t clamped_drop = 0u;
            const uint32_t max_cand = std::min<uint32_t>(drop_mip_levels, static_cast<uint32_t>(old_mips - 1u));
            for (uint32_t d = 1u; d <= max_cand; ++d) {
                const NSUInteger nw = std::max<NSUInteger>(1u, old_w >> d);
                const NSUInteger nh = std::max<NSUInteger>(1u, old_h >> d);
                if (nw < 16u && nh < 16u) break;
                if (is_comp && ((nw % static_cast<NSUInteger>(bw)) != 0u || (nh % static_cast<NSUInteger>(bh)) != 0u)) {
                    continue;
                }
                clamped_drop = d;
            }
            if (clamped_drop == 0u) return false;

            const NSUInteger new_w = std::max<NSUInteger>(1u, old_w >> clamped_drop);
            const NSUInteger new_h = std::max<NSUInteger>(1u, old_h >> clamped_drop);
            const NSUInteger new_mips = old_mips - clamped_drop;

            // Ensure any queued upload / generateMipmaps for old_tex is submitted strictly before this blit
            FlushPendingUploads(false);

            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:old_tex.pixelFormat
                                                                                          width:new_w
                                                                                         height:new_h
                                                                                      mipmapped:(new_mips > 1u ? YES : NO)];
            td.mipmapLevelCount = new_mips;
            td.usage = MTLTextureUsageShaderRead;
            td.storageMode = MTLStorageModePrivate;
            id<MTLTexture> new_tex = [device_ newTextureWithDescriptor:td];
            if (!new_tex) return false;

            id<MTLBlitCommandEncoder> blit = EnsurePendingUploadBlit(0u);
            if (!blit) return false;
            for (NSUInteger dst_lvl = 0u; dst_lvl < new_mips; ++dst_lvl) {
                const NSUInteger src_lvl = static_cast<NSUInteger>(clamped_drop) + dst_lvl;
                const NSUInteger src_mw = std::max<NSUInteger>(1u, old_w >> src_lvl);
                const NSUInteger src_mh = std::max<NSUInteger>(1u, old_h >> src_lvl);
                const NSUInteger dst_mw = std::max<NSUInteger>(1u, new_w >> dst_lvl);
                const NSUInteger dst_mh = std::max<NSUInteger>(1u, new_h >> dst_lvl);
                const NSUInteger cw = std::min(src_mw, dst_mw);
                const NSUInteger ch = std::min(src_mh, dst_mh);
                if (cw == 0u || ch == 0u) continue;
                [blit copyFromTexture:old_tex
                          sourceSlice:0
                          sourceLevel:src_lvl
                         sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(cw, ch, 1)
                            toTexture:new_tex
                     destinationSlice:0
                     destinationLevel:dst_lvl
                    destinationOrigin:MTLOriginMake(0, 0, 0)];
            }
            // Keep old_tex alive until both this blit command buffer AND any in-flight frames finish
            pending_upload_tex_keepalive_.push_back(old_tex);
            deferred_release_textures_.emplace_back(submitted_frame_seq_, old_tex);

            const uint64_t new_bytes = ComputeMetalTextureMipChainBytes(old_tex.pixelFormat, new_w, new_h, new_mips);
            auto old_bit = texture_gpu_bytes_.find(texture_id);
            if (old_bit != texture_gpu_bytes_.end()) {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, old_bit->second);
            }
            texture_gpu_bytes_[texture_id] = new_bytes;
            allocated_gpu_bytes_ += new_bytes;
            texture_cache_[texture_id] = new_tex;
            if (out_new_gpu_bytes) *out_new_gpu_bytes = new_bytes;
            return true;
        }
    }

    // Issue #71 (DX12 #21/#23 Parity): Persistent GPU-Resident FVioGpuScene 16 MiB Upload Ring Streaming
    bool SyncGpuSceneBuffer(FVioGpuSceneBuffer& gpu_scene) override {
        if (!initialized_ || !device_) return false;
        @autoreleasepool {
            constexpr size_t kRingBytes = 16ULL * 1024ULL * 1024ULL;
            constexpr size_t kElemBytes = sizeof(FVioGpuSceneInstance);
            const auto& instances = gpu_scene.Instances();
            const uint32_t inst_count = static_cast<uint32_t>(instances.size());

            if (!gpu_scene_ring_buf_) {
                gpu_scene_ring_buf_ = [device_ newBufferWithLength:kRingBytes options:MTLResourceStorageModeShared];
                if (!gpu_scene_ring_buf_) return false;
                gpu_scene_ring_head_ = 0u;
            }
            if (!gpu_scene_buf_ || inst_count > gpu_scene_capacity_) {
                uint32_t new_cap = std::max<uint32_t>(std::max<uint32_t>(inst_count, 4096u), gpu_scene_capacity_ * 2u);
                id<MTLBuffer> new_buf = [device_ newBufferWithLength:static_cast<size_t>(new_cap) * kElemBytes
                                                             options:MTLResourceStorageModePrivate];
                if (!new_buf) return false;
                if (gpu_scene_buf_ && gpu_scene_capacity_ > 0u) {
                    id<MTLBlitCommandEncoder> blit = EnsurePendingUploadBlit(0u);
                    if (blit) {
                        [blit copyFromBuffer:gpu_scene_buf_
                                sourceOffset:0
                                    toBuffer:new_buf
                           destinationOffset:0
                                        size:static_cast<size_t>(gpu_scene_capacity_) * kElemBytes];
                    }
                }
                gpu_scene_buf_ = new_buf;
                gpu_scene_capacity_ = new_cap;
            }

            std::vector<std::pair<uint32_t, uint32_t>> ranges;
            const uint32_t dirty_total = gpu_scene.CollectDirtyRanges(ranges);
            uint8_t* ring_base = static_cast<uint8_t*>([gpu_scene_ring_buf_ contents]);

            for (const auto& r : ranges) {
                uint32_t slot_cur = r.first;
                uint32_t slot_rem = r.second;
                while (slot_rem > 0u && slot_cur < inst_count) {
                    const uint32_t max_chunk = static_cast<uint32_t>(kRingBytes / kElemBytes);
                    uint32_t take = std::min(slot_rem, max_chunk);
                    size_t copy_bytes = static_cast<size_t>(take) * kElemBytes;
                    if (gpu_scene_ring_head_ + copy_bytes > kRingBytes) {
                        // Flush current ring chunk before wrapping so GPU never reads overwritten bytes
                        FlushPendingUploads(false);
                        gpu_scene_ring_head_ = 0u;
                        gpu_scene_stats_.ring_wraps++;
                    }
                    std::memcpy(ring_base + gpu_scene_ring_head_,
                                &instances[slot_cur],
                                copy_bytes);
                    id<MTLBlitCommandEncoder> blit = EnsurePendingUploadBlit(0u);
                    if (blit) {
                        [blit copyFromBuffer:gpu_scene_ring_buf_
                                sourceOffset:gpu_scene_ring_head_
                                    toBuffer:gpu_scene_buf_
                           destinationOffset:static_cast<size_t>(slot_cur) * kElemBytes
                                        size:copy_bytes];
                    }
                    gpu_scene_ring_head_ += copy_bytes;
                    gpu_scene_stats_.ring_bytes_uploaded += copy_bytes;
                    slot_cur += take;
                    slot_rem -= take;
                }
            }

            const auto sc_stats = gpu_scene.GetStats();
            gpu_scene_stats_.capacity_instances = gpu_scene_capacity_;
            gpu_scene_stats_.active_instances = sc_stats.active_instances;
            gpu_scene_stats_.last_dirty_ranges = static_cast<uint32_t>(ranges.size());
            gpu_scene_stats_.last_dirty_instances = dirty_total;
            gpu_scene_stats_.total_dirty_uploads += dirty_total;
            gpu_scene_stats_.srv_descriptor_index = 1u; // Stable slot across ring wraps & resizes
            return true;
        }
    }

    GpuSceneRingStats LastGpuSceneRingStats() const override {
        return gpu_scene_stats_;
    }

    bool ComputeSkinAndMorph(const GpuSkinVertex* in_verts, uint32_t vertex_count,
                             const GpuMat4* bone_matrices, uint32_t bone_count,
                             const GpuMorphDelta* morph_deltas, uint32_t morph_delta_count,
                             GpuVertex* out_verts) override {
        if (!initialized_ || !in_verts || !out_verts || vertex_count == 0) return false;
        @autoreleasepool {
            id<MTLBuffer> inBuf = [device_ newBufferWithBytes:in_verts
                                                       length:sizeof(GpuSkinVertex) * vertex_count
                                                      options:MTLResourceStorageModeShared];
            GpuMat4 identity{};
            identity.m[0] = identity.m[5] = identity.m[10] = identity.m[15] = 1.f;
            id<MTLBuffer> boneBuf = (bone_count > 0 && bone_matrices)
                ? [device_ newBufferWithBytes:bone_matrices length:sizeof(GpuMat4) * bone_count options:MTLResourceStorageModeShared]
                : [device_ newBufferWithBytes:&identity length:sizeof(GpuMat4) options:MTLResourceStorageModeShared];

            // Pack sparse morph deltas into O(1) dense lookup table indexed by source_vertex_id
            std::vector<GpuMorphDelta> dense_deltas;
            if (morph_delta_count > 0 && morph_deltas) {
                uint32_t max_id = 0;
                for (uint32_t i = 0; i < morph_delta_count; ++i) {
                    if (morph_deltas[i].source_vertex_id > max_id && morph_deltas[i].source_vertex_id < 4000000u) {
                        max_id = morph_deltas[i].source_vertex_id;
                    }
                }
                dense_deltas.resize(static_cast<size_t>(max_id) + 1u);
                for (uint32_t i = 0; i < morph_delta_count; ++i) {
                    const auto& s = morph_deltas[i];
                    if (s.source_vertex_id >= dense_deltas.size()) continue;
                    auto& dst = dense_deltas[s.source_vertex_id];
                    dst.pos_delta[0] += s.pos_delta[0] * s.weight;
                    dst.pos_delta[1] += s.pos_delta[1] * s.weight;
                    dst.pos_delta[2] += s.pos_delta[2] * s.weight;
                    dst.norm_delta[0] += s.norm_delta[0] * s.weight;
                    dst.norm_delta[1] += s.norm_delta[1] * s.weight;
                    dst.norm_delta[2] += s.norm_delta[2] * s.weight;
                    dst.source_vertex_id = s.source_vertex_id;
                    dst.weight = 1.f;
                }
            }

            GpuMorphDelta dummyDelta{};
            const uint32_t dense_count = static_cast<uint32_t>(dense_deltas.size());
            id<MTLBuffer> deltaBuf = (dense_count > 0)
                ? [device_ newBufferWithBytes:dense_deltas.data() length:sizeof(GpuMorphDelta) * dense_count options:MTLResourceStorageModeShared]
                : [device_ newBufferWithBytes:&dummyDelta length:sizeof(GpuMorphDelta) options:MTLResourceStorageModeShared];

            id<MTLBuffer> outBuf = [device_ newBufferWithLength:sizeof(GpuVertex) * vertex_count
                                                        options:MTLResourceStorageModeShared];

            SkinParamsGpu params{vertex_count, bone_count, dense_count, 0};

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:skin_pso_];
            [enc setBuffer:inBuf offset:0 atIndex:0];
            [enc setBuffer:boneBuf offset:0 atIndex:1];
            [enc setBuffer:deltaBuf offset:0 atIndex:2];
            [enc setBuffer:outBuf offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:boneBuf offset:0 atIndex:5];
            [enc setBuffer:outBuf offset:0 atIndex:6];

            NSUInteger tg = std::min<NSUInteger>(skin_pso_.maxTotalThreadsPerThreadgroup, 256);
            MTLSize grid = MTLSizeMake(vertex_count, 1, 1);
            MTLSize group = MTLSizeMake(tg, 1, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:group];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError && cb.error) {
                std::fprintf(stderr, "LogOooMetal: Error: Metal command buffer error: %s\n",
                             cb.error.localizedDescription ? cb.error.localizedDescription.UTF8String : "unknown");
            }

            std::memcpy(out_verts, [outBuf contents], sizeof(GpuVertex) * vertex_count);
            return true;
        }
    }

    bool SimulateGpuParticles(const GpuParticleSimParams& params,
                              std::vector<GpuParticleState>& io_particles) override {
        if (!initialized_ || !particle_sim_pso_ || io_particles.empty() || params.count == 0u) {
            return false;
        }
        @autoreleasepool {
            const uint32_t count = std::min<uint32_t>(params.count, static_cast<uint32_t>(io_particles.size()));
            GpuParticleSimParams p = params;
            p.count = count;
            const size_t bytes = static_cast<size_t>(count) * sizeof(GpuParticleState);
            if (!particle_sim_buf_ || particle_sim_buf_.length < bytes) {
                particle_sim_buf_ = [device_ newBufferWithLength:std::max<size_t>(bytes, 65536u)
                                                         options:MTLResourceStorageModeShared];
            }
            if (!particle_sim_buf_) return false;
            std::memcpy([particle_sim_buf_ contents], io_particles.data(), bytes);

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
            [cenc setComputePipelineState:particle_sim_pso_];
            [cenc setBuffer:particle_sim_buf_ offset:0 atIndex:0];
            [cenc setBytes:&p length:sizeof(p) atIndex:1];
            NSUInteger tg = std::min<NSUInteger>(particle_sim_pso_.maxTotalThreadsPerThreadgroup, 256);
            [cenc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [cenc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError && cb.error) {
                std::fprintf(stderr, "LogOooMetal: Error: Metal command buffer error: %s\n",
                             cb.error.localizedDescription ? cb.error.localizedDescription.UTF8String : "unknown");
            }

            std::memcpy(io_particles.data(), [particle_sim_buf_ contents], bytes);
            return true;
        }
    }

    bool RenderFrame(const GpuFrameConstants& frame,
                     const std::vector<RenderDrawItem>& draws,
                     const std::vector<GpuHudQuad>& hud_quads,
                     void* drawable_layer) override {
        static const std::vector<GpuSkinDispatchItem> kEmptySkin;
        return RenderFrameEx(frame, kEmptySkin, draws, hud_quads, drawable_layer);
    }

    bool RenderFrameEx(const GpuFrameConstants& frame,
                       const std::vector<GpuSkinDispatchItem>& skin_dispatches,
                       const std::vector<RenderDrawItem>& draws,
                       const std::vector<GpuHudQuad>& hud_quads,
                       void* drawable_layer) override {
        static const std::vector<GpuDecalItem> kEmptyDecals;
        return RenderFrameAAA(frame, skin_dispatches, draws, kEmptyDecals, hud_quads, drawable_layer);
    }

    bool RenderFrameAAA(const GpuFrameConstants& frame_in,
                        const std::vector<GpuSkinDispatchItem>& skin_dispatches,
                        const std::vector<RenderDrawItem>& draws,
                        const std::vector<GpuDecalItem>& decals,
                        const std::vector<GpuHudQuad>& hud_quads,
                        void* drawable_layer) override {
        struct ArmedCaptureFailGuard {
            MetalRHIDevice* dev;
            ~ArmedCaptureFailGuard() {
                if (dev) dev->FailArmedAsyncCaptureIfPending();
            }
        } armed_capture_guard{this};
        if (!initialized_) return false;
        @autoreleasepool {
            // Issue #67: Defer [layer nextDrawable] until right before Pass 6 (avoid stalling CPU on VSync).
            // Validate target dimensions from CAMetalLayer.drawableSize (windowed) or offscreen_color_ (headless).
            if (!headless_ && drawable_layer) {
                CAMetalLayer* layer = (__bridge CAMetalLayer*)drawable_layer;
                CGSize dsz = layer.drawableSize;
                int lw = std::max(1, static_cast<int>(std::lrint(dsz.width)));
                int lh = std::max(1, static_cast<int>(std::lrint(dsz.height)));
                if (lw != width_ || lh != height_) {
                    Resize(lw, lh);
                }
            } else if (!offscreen_color_) {
                return false;
            }

            // Flush any pending async resource uploads before encoding this frame so GPU sees them in-order
            FlushPendingUploads(false);

            // Issue #67: Triple-buffered CPU/GPU frame pipelining (zero [cb waitUntilCompleted] in RenderFrameAAA)
            if (in_flight_sem_) {
                dispatch_semaphore_wait(in_flight_sem_, DISPATCH_TIME_FOREVER);
            }
            const uint32_t slot_idx = frame_ring_idx_;
            frame_ring_idx_ = (frame_ring_idx_ + 1u) % kMaxFramesInFlight;
            FrameRingSlot& slot = frame_slots_[slot_idx];
            id<MTLBuffer> frame_cb = slot.frame_cb_buf;
            if (!frame_cb) {
                if (in_flight_sem_) dispatch_semaphore_signal(in_flight_sem_);
                return false;
            }
            const uint64_t this_frame_seq = ++submitted_frame_seq_;
            ReapDeferredTextures();

            auto ensureSlotBuf = [&](__strong id<MTLBuffer>& buf, size_t need, MTLResourceOptions opts = MTLResourceStorageModeShared) {
                if (!buf || buf.length < need) {
                    buf = [device_ newBufferWithLength:std::max<size_t>(need, 4096u) options:opts];
                }
            };

            GpuFrameConstants frame = frame_in;
            FinalizeFrameCameraRelativeProjection(frame);
            if (!taa_initialized_) {
                frame.jitter_params[2] = 0.0f; // Never read uninitialized TAA history on frame 0 / resize!
            }
            const uint32_t aaa_flags = static_cast<uint32_t>(frame.jitter_params[3]);
            const bool camera_cut = ((aaa_flags & kRhiAaaFlagCameraCut) != 0u);
            const bool enable_gtao = ((aaa_flags & 1u) != 0u);
            const bool enable_bloom = ((aaa_flags & 4u) != 0u) && (frame.post_params[1] > 1e-3f);
            const uint32_t local_shadow_cnt = std::min<uint32_t>(static_cast<uint32_t>(frame.pp_fade_sss[3]), 4u);
            const bool enable_vsm = ((aaa_flags & 2048u) != 0u) && (frame.shadow_params[0] > 0.5f) &&
                                    (vsm_mark_pso_ != nil) && (vsm_page_pso_ != nil);
            // Keep matrix-cached CSM cascades 0..2 active on Metal at near-zero amortized cost
            // so non-resident/capped VSM pages fall back seamlessly to crisp 2048px cascade 0/1.
            const bool vsm_covers_near_cascades = false;
            if (vsm_covers_near_cascades) {
                frame.jitter_params[3] = static_cast<float>(aaa_flags | 16384u);
            }
            std::memcpy([frame_cb contents], &frame, sizeof(frame));

            // Issue #65/#112: Hardware MTLCounterSampleBuffer 4-boundary render + compute pass timestamp recording
            auto pass_recs = std::make_shared<std::vector<GpuRawPassTimingSpec>>();
            pass_recs->reserve(24);
            uint32_t next_sample_idx = 0u;
            std::vector<GpuRawEncoderSampleSpec> cur_pass_encoders;
            cur_pass_encoders.reserve(8);
            const bool collect_counters = supports_stage_timestamps_ && gpu_timestamp_counters_enabled_ && (slot.counter_buf != nil);
            const bool explicit_prof = explicit_gpu_profiling_;
            auto beginPassTiming = [&]() {
                cur_pass_encoders.clear();
                return FPlatformTime::Seconds();
            };
            auto attachRenderTimestamps = [&](MTLRenderPassDescriptor* rpd) {
                GpuRawEncoderSampleSpec spec{};
                spec.kind = EGpuEncoderKind::Render;
                if (@available(macOS 11.0, *)) {
                    if (collect_counters && next_sample_idx + 4u <= kMaxCounterSamples) {
                        const uint32_t s0 = next_sample_idx++;
                        const uint32_t s1 = next_sample_idx++;
                        const uint32_t s2 = next_sample_idx++;
                        const uint32_t s3 = next_sample_idx++;
                        rpd.sampleBufferAttachments[0].sampleBuffer = slot.counter_buf;
                        rpd.sampleBufferAttachments[0].startOfVertexSampleIndex = s0;
                        rpd.sampleBufferAttachments[0].endOfVertexSampleIndex = s1;
                        rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = s2;
                        rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex = s3;
                        spec.s0 = s0;
                        spec.s1 = s1;
                        spec.s2 = s2;
                        spec.s3 = s3;
                    }
                }
                cur_pass_encoders.push_back(spec);
            };
            auto newComputeEncoder = [&](id<MTLCommandBuffer> cmd) -> id<MTLComputeCommandEncoder> {
                GpuRawEncoderSampleSpec spec{};
                spec.kind = EGpuEncoderKind::Compute;
                if (@available(macOS 11.0, *)) {
                    if (collect_counters && next_sample_idx + 2u <= kMaxCounterSamples) {
                        const uint32_t s0 = next_sample_idx++;
                        const uint32_t s1 = next_sample_idx++;
                        MTLComputePassDescriptor* cpd = [MTLComputePassDescriptor computePassDescriptor];
                        cpd.sampleBufferAttachments[0].sampleBuffer = slot.counter_buf;
                        cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = s0;
                        cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = s1;
                        spec.s0 = s0;
                        spec.s1 = s1;
                        cur_pass_encoders.push_back(spec);
                        return [cmd computeCommandEncoderWithDescriptor:cpd];
                    }
                }
                cur_pass_encoders.push_back(spec);
                return [cmd computeCommandEncoder];
            };
            auto markPass = [&](const char* name, double t_start) {
                GpuRawPassTimingSpec rec{};
                rec.name = name ? name : "";
                rec.cpu_ms = (FPlatformTime::Seconds() - t_start) * 1000.0;
                rec.encoders = cur_pass_encoders;
                pass_recs->push_back(std::move(rec));
                cur_pass_encoders.clear();
            };

            GpuIndirectStats frame_gpu_driven_stats{};
            GpuVisBufStats frame_visbuf_stats{};

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];

            // Pass 0: Batched Zero-Copy GPU-Resident Compute Skinning + Morphs (per-slot ring buffers)
            double tp = beginPassTiming();
            if (!skin_dispatches.empty()) {
                bone_scratch_.clear();
                prev_bone_scratch_.clear();
                delta_scratch_.clear();
                struct ResolvedDispatch {
                    id<MTLBuffer> in_vbuf;
                    id<MTLBuffer> out_vbuf;
                    id<MTLBuffer> out_prev_pos_buf;
                    uint32_t vertex_count;
                    uint32_t bone_offset;
                    uint32_t bone_count;
                    uint32_t prev_bone_offset;
                    uint32_t prev_mode;
                    uint32_t delta_offset;
                    uint32_t delta_count;
                };
                std::vector<ResolvedDispatch> resolved;
                resolved.reserve(skin_dispatches.size());

                GpuMat4 identity{};
                identity.m[0] = identity.m[5] = identity.m[10] = identity.m[15] = 1.f;
                GpuMorphDelta zero_delta{};

                for (const auto& sd : skin_dispatches) {
                    auto ait = skin_asset_cache_.find(sd.asset_id);
                    if (ait == skin_asset_cache_.end() || !ait->second.base_vbuf || !ait->second.ibuf) continue;
                    const auto& sa = ait->second;
                    if (sa.vcount == 0) continue;

                    auto& inst = mesh_cache_[sd.instance_mesh_id];
                    const bool had_prior_binding = inst.prev_pose_valid;
                    const bool was_drawn_last_frame = had_prior_binding && (inst.last_drawn_frame + 1u == this_frame_seq);
                    const bool need_vbuf_alloc = (!inst.vbuf || inst.vcount != sa.vcount);
                    const bool asset_or_topo_changed = need_vbuf_alloc ||
                        (inst.bound_asset_id != sd.asset_id) ||
                        (inst.bound_asset_revision != sa.upload_revision) ||
                        (inst.ibuf != sa.ibuf) ||
                        (inst.icount != sa.icount) ||
                        (inst.use_16bit_indices != sa.use_16bit_indices);

                    if (need_vbuf_alloc) {
                        allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, inst.gpu_bytes);
                        size_t vbytes = sizeof(GpuVertex) * sa.vcount;
                        size_t pbytes = sizeof(float) * 4u * sa.vcount;
                        inst.vbuf = [device_ newBufferWithLength:vbytes options:MTLResourceStorageModePrivate];
                        inst.prev_pos_buf = [device_ newBufferWithLength:pbytes options:MTLResourceStorageModePrivate];
                        inst.vcount = sa.vcount;
                        inst.gpu_bytes = vbytes + pbytes;
                        allocated_gpu_bytes_ += (vbytes + pbytes);
                    }
                    if (!inst.prev_pos_buf) {
                        size_t pbytes = sizeof(float) * 4u * sa.vcount;
                        inst.prev_pos_buf = [device_ newBufferWithLength:pbytes options:MTLResourceStorageModePrivate];
                        inst.gpu_bytes += pbytes;
                        allocated_gpu_bytes_ += pbytes;
                    }
                    // Issue #132: Always update index binding, count, and index width independently of vertex buffer reuse.
                    inst.ibuf = sa.ibuf;
                    inst.icount = sa.icount;
                    inst.use_16bit_indices = sa.use_16bit_indices;
                    inst.is_skinned_inst = true;

                    if (asset_or_topo_changed) {
                        inst.bound_asset_id = sd.asset_id;
                        inst.bound_asset_revision = sa.upload_revision;
                        inst.prev_pose_valid = false;
                        inst.has_prev_pos = false;
                        // Clear incompatible RT BLAS cache for this instance mesh ID
                        auto bgit = rt_blas_gpu_bytes_.find(sd.instance_mesh_id);
                        if (bgit != rt_blas_gpu_bytes_.end()) {
                            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, bgit->second);
                            rt_blas_gpu_bytes_.erase(bgit);
                        }
                        rt_blas_cache_.erase(sd.instance_mesh_id);
                        rt_blas_tri_counts_.erase(sd.instance_mesh_id);
                        for (auto sit2 = rt_submesh_blas_cache_.begin(); sit2 != rt_submesh_blas_cache_.end(); ) {
                            if (sit2->first.mesh_id == sd.instance_mesh_id) {
                                auto gb = rt_submesh_blas_gpu_bytes_.find(sit2->first);
                                if (gb != rt_submesh_blas_gpu_bytes_.end()) {
                                    allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, gb->second);
                                    rt_submesh_blas_gpu_bytes_.erase(gb);
                                }
                                sit2 = rt_submesh_blas_cache_.erase(sit2);
                            } else {
                                ++sit2;
                            }
                        }
                    }

                    uint32_t boff = static_cast<uint32_t>(bone_scratch_.size());
                    uint32_t bcnt = sd.bone_count;
                    if (bcnt > 0 && sd.bone_matrices) {
                        bone_scratch_.insert(bone_scratch_.end(), sd.bone_matrices, sd.bone_matrices + bcnt);
                    } else {
                        bone_scratch_.push_back(identity);
                    }

                    uint32_t pboff = static_cast<uint32_t>(prev_bone_scratch_.size());
                    const bool has_explicit_prev_bones = (bcnt > 0 && sd.prev_bone_matrices != nullptr);
                    if (has_explicit_prev_bones) {
                        prev_bone_scratch_.insert(prev_bone_scratch_.end(), sd.prev_bone_matrices, sd.prev_bone_matrices + bcnt);
                    } else if (bcnt > 0 && sd.bone_matrices) {
                        prev_bone_scratch_.insert(prev_bone_scratch_.end(), sd.bone_matrices, sd.bone_matrices + bcnt);
                    } else {
                        prev_bone_scratch_.push_back(identity);
                    }

                    // Issue #131: Retain previous deformed local position from inst.vbuf across continuous visibility
                    // so morph-only and combined bone+morph animations emit exact motion vectors.
                    uint32_t prev_mode = 0u;
                    if (!asset_or_topo_changed && !sd.reset_motion_history && was_drawn_last_frame) {
                        prev_mode = 2u;
                        inst.has_prev_pos = true;
                    } else if (!had_prior_binding && !sd.reset_motion_history && has_explicit_prev_bones) {
                        prev_mode = 1u;
                        inst.has_prev_pos = true;
                    } else {
                        prev_mode = 0u;
                        inst.has_prev_pos = false;
                    }

                    uint32_t doff = static_cast<uint32_t>(delta_scratch_.size());
                    uint32_t dcnt = 0;
                    if (sd.morph_delta_count > 0 && sd.morph_deltas) {
                        uint32_t max_id = 0;
                        for (uint32_t i = 0; i < sd.morph_delta_count; ++i) {
                            if (sd.morph_deltas[i].source_vertex_id > max_id && sd.morph_deltas[i].source_vertex_id < 4000000u) {
                                max_id = sd.morph_deltas[i].source_vertex_id;
                            }
                        }
                        dcnt = max_id + 1u;
                        delta_scratch_.resize(doff + dcnt, zero_delta);
                        for (uint32_t i = 0; i < sd.morph_delta_count; ++i) {
                            const auto& s = sd.morph_deltas[i];
                            if (s.source_vertex_id >= dcnt) continue;
                            auto& dst = delta_scratch_[doff + s.source_vertex_id];
                            dst.pos_delta[0] += s.pos_delta[0] * s.weight;
                            dst.pos_delta[1] += s.pos_delta[1] * s.weight;
                            dst.pos_delta[2] += s.pos_delta[2] * s.weight;
                            dst.norm_delta[0] += s.norm_delta[0] * s.weight;
                            dst.norm_delta[1] += s.norm_delta[1] * s.weight;
                            dst.norm_delta[2] += s.norm_delta[2] * s.weight;
                            dst.source_vertex_id = s.source_vertex_id;
                            dst.weight = 1.f;
                        }
                    } else {
                        delta_scratch_.push_back(zero_delta);
                    }

                    // Issue #133: Compute tight CPU-side deformed local bounds (bones + morphs, zero GPU readback) for VSM invalidation.
                    {
                        FBox base_bb = sa.local_bounds;
                        if (base_bb.IsValid) {
                            double max_morph_pad = 0.0;
                            for (uint32_t di = 0; di < dcnt; ++di) {
                                const auto& d = delta_scratch_[doff + di];
                                if (d.weight == 0.f) continue;
                                const double mag = std::sqrt(
                                    static_cast<double>(d.pos_delta[0]) * d.pos_delta[0] +
                                    static_cast<double>(d.pos_delta[1]) * d.pos_delta[1] +
                                    static_cast<double>(d.pos_delta[2]) * d.pos_delta[2]);
                                if (mag > max_morph_pad) max_morph_pad = mag;
                            }
                            if (max_morph_pad > 0.0) {
                                base_bb.Min -= FVector(max_morph_pad, max_morph_pad, max_morph_pad);
                                base_bb.Max += FVector(max_morph_pad, max_morph_pad, max_morph_pad);
                            }
                            FBox deformed_bb{};
                            if (bcnt > 0 && sd.bone_matrices) {
                                for (uint32_t bi = 0; bi < bcnt; ++bi) {
                                    FBox bxf = TransformLocalBoxMtl(base_bb, sd.bone_matrices[bi]);
                                    if (bxf.IsValid) {
                                        ExpandBoxPointMtl(deformed_bb, bxf.Min);
                                        ExpandBoxPointMtl(deformed_bb, bxf.Max);
                                    }
                                }
                            } else {
                                deformed_bb = base_bb;
                            }
                            inst.local_bounds = deformed_bb;
                        }
                    }

                    // Hash current bone + morph payload to advance deform_revision only when pose actually changes
                    uint64_t pm_hash = 14695981039346656037ULL;
                    auto mixPm = [&](uint64_t v) { pm_hash ^= v; pm_hash *= 1099511628211ULL; };
                    mixPm(static_cast<uint64_t>(std::hash<Uuid7>{}(sd.asset_id)));
                    mixPm(sa.upload_revision);
                    mixPm(static_cast<uint64_t>(bcnt));
                    if (bcnt > 0 && sd.bone_matrices) {
                        for (uint32_t bi = 0; bi < bcnt; ++bi) {
                            uint64_t mw[8];
                            std::memcpy(mw, sd.bone_matrices[bi].m, sizeof(mw));
                            for (int w = 0; w < 8; ++w) mixPm(mw[w]);
                        }
                    }
                    mixPm(static_cast<uint64_t>(dcnt));
                    for (uint32_t di = 0; di < dcnt; ++di) {
                        const auto& d = delta_scratch_[doff + di];
                        if (d.weight == 0.f && d.pos_delta[0] == 0.f && d.pos_delta[1] == 0.f && d.pos_delta[2] == 0.f) continue;
                        uint64_t dw[4];
                        std::memcpy(dw, &d, sizeof(dw));
                        for (int w = 0; w < 4; ++w) mixPm(dw[w]);
                    }
                    if (asset_or_topo_changed || pm_hash != inst.last_pose_morph_hash) {
                        inst.last_pose_morph_hash = pm_hash;
                        inst.deform_revision++;
                    }
                    inst.prev_pose_valid = true;
                    inst.last_skinned_frame = this_frame_seq;

                    resolved.push_back({sa.base_vbuf, inst.vbuf, inst.prev_pos_buf, sa.vcount,
                                        boff, bcnt, pboff, prev_mode, doff, dcnt});
                }

                if (!resolved.empty()) {
                    size_t boneBytes = sizeof(GpuMat4) * std::max<size_t>(1, bone_scratch_.size());
                    ensureSlotBuf(slot.bone_ring_buf, std::max<size_t>(boneBytes, 65536u));
                    std::memcpy([slot.bone_ring_buf contents], bone_scratch_.data(), sizeof(GpuMat4) * bone_scratch_.size());

                    size_t prevBoneBytes = sizeof(GpuMat4) * std::max<size_t>(1, prev_bone_scratch_.size());
                    ensureSlotBuf(slot.prev_bone_ring_buf, std::max<size_t>(prevBoneBytes, 65536u));
                    std::memcpy([slot.prev_bone_ring_buf contents], prev_bone_scratch_.data(), sizeof(GpuMat4) * prev_bone_scratch_.size());

                    size_t deltaBytes = sizeof(GpuMorphDelta) * std::max<size_t>(1, delta_scratch_.size());
                    ensureSlotBuf(slot.delta_ring_buf, std::max<size_t>(deltaBytes, 65536u));
                    std::memcpy([slot.delta_ring_buf contents], delta_scratch_.data(), sizeof(GpuMorphDelta) * delta_scratch_.size());

                    id<MTLComputeCommandEncoder> cenc = newComputeEncoder(cb);
                    [cenc setComputePipelineState:skin_pso_];
                    NSUInteger tg = std::min<NSUInteger>(skin_pso_.maxTotalThreadsPerThreadgroup, 256);
                    for (const auto& rd : resolved) {
                        SkinParamsGpu params{rd.vertex_count, rd.bone_count, rd.delta_count, rd.prev_mode};
                        [cenc setBuffer:rd.in_vbuf offset:0 atIndex:0];
                        [cenc setBuffer:slot.bone_ring_buf offset:sizeof(GpuMat4) * rd.bone_offset atIndex:1];
                        [cenc setBuffer:slot.delta_ring_buf offset:sizeof(GpuMorphDelta) * rd.delta_offset atIndex:2];
                        [cenc setBuffer:rd.out_vbuf offset:0 atIndex:3];
                        [cenc setBytes:&params length:sizeof(params) atIndex:4];
                        [cenc setBuffer:slot.prev_bone_ring_buf offset:sizeof(GpuMat4) * rd.prev_bone_offset atIndex:5];
                        [cenc setBuffer:rd.out_prev_pos_buf offset:0 atIndex:6];
                        [cenc dispatchThreads:MTLSizeMake(rd.vertex_count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    }
                    [cenc endEncoding];
                }
            }
            markPass("SkinningCompute", tp);

            // Pass 0b: Phase 2 Precomputed Hillaire 2020 Sky Atmosphere LUTs + Prefiltered HDR Sky Cubemap IBL
            // + Phase 4C Async Compute Overlap (dispatches independent Sky LUTs + Clustered Light Culling onto
            // secondary async_compute_queue_ concurrently with Pass 0 Skinning & Pass 1 VSM/CSM/Local/Point Shadows,
            // synchronizing via MTLEvent right before Pass 2 HdrGeometryMRT!)
            bool enable_async_compute = true;
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.AsyncCompute"))) {
                enable_async_compute = (cv->GetInt() != 0);
            }
            enable_async_compute = enable_async_compute && (async_compute_queue_ != nil) && (async_compute_event_ != nil);
            uint64_t frame_async_wait_val = 0u;
            bool ran_clustered_light_async = false;

            tp = beginPassTiming();
            {
                bool sun_changed = !sky_ibl_valid_;
                const float cur_sun[12] = {
                    frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2], frame.sun_dir[3],
                    frame.sun_color[0], frame.sun_color[1], frame.sun_color[2], frame.sun_color[3],
                    frame.sky_color[0], frame.sky_color[1], frame.sky_color[2], 0.0f
                };
                if (!sun_changed) {
                    for (int k = 0; k < 12; ++k) {
                        if (std::fabs(cur_sun[k] - last_ibl_sun_[k]) > 1e-3f) { sun_changed = true; break; }
                    }
                }
                bool aerial_dirty = !sky_aerial_lut_valid_ || sun_changed;
                if (!aerial_dirty) {
                    for (int k = 0; k < 4; ++k) {
                        if (std::fabs(frame.sun_dir[k] - last_aerial_sun_dir_[k]) > 1e-4f ||
                            std::fabs(frame.sun_color[k] - last_aerial_sun_color_[k]) > 1e-4f) {
                            aerial_dirty = true;
                            break;
                        }
                    }
                    for (int k = 0; k < 3 && !aerial_dirty; ++k) {
                        if (std::fabs(frame.sky_color[k] - last_aerial_sky_color_[k]) > 1e-4f ||
                            std::fabs(frame.camera_pos[k] - last_aerial_cam_pos_[k]) > 1e-2f) {
                            aerial_dirty = true;
                        }
                    }
                    for (int k = 0; k < 16 && !aerial_dirty; ++k) {
                        if (std::fabs(frame.inv_view_proj.m[k] - last_aerial_inv_vp_[k]) > 1e-5f) {
                            aerial_dirty = true;
                        }
                    }
                }
                const bool sky_ready = (sky_ibl_cubemap_ && brdf_lut_tex_ && brdf_lut_pso_ && sky_ibl_bake_pso_ && sky_ibl_prefilter_pso_);
                const bool need_static_atmo = sky_ready && !sky_atmo_static_luts_baked_ &&
                    sky_trans_lut_pso_ && sky_ms_lut_pso_ && sky_trans_lut_tex_ && sky_ms_lut_tex_;
                const bool need_aerial = sky_ready && (aerial_dirty || need_static_atmo) &&
                    sky_aerial_lut_pso_ && sky_trans_lut_tex_ && sky_ms_lut_tex_ && sky_aerial_lut_tex_;
                const bool dynamic_sky_clouds = ((aaa_flags & 256u) != 0u) || (cloud_u_.altitude_coverage[3] > 0.5f);
                const bool refresh_sky = sky_ready && (sun_changed || need_static_atmo || (dynamic_sky_clouds && ((++sky_ibl_frame_ % 32u) == 0u)));
                const bool need_sky_work = sky_ready && (!brdf_lut_baked_ || need_static_atmo || need_aerial || refresh_sky);
                const bool need_cluster_work = (clustered_light_count_ > 0u && clustered_light_cull_pso_ &&
                                                clustered_lights_buf_ && cluster_grid_buf_ && cluster_indices_buf_);

                const bool run_on_async = enable_async_compute && (need_sky_work || need_cluster_work);
                id<MTLCommandBuffer> async_cb = nil;
                uint32_t async_dispatches = 0u;
                if (run_on_async) {
                    async_cb = [async_compute_queue_ commandBuffer];
                    if (async_cb) {
                        if (@available(macOS 10.14, *)) {
                            if (gfx_read_done_signal_val_ > 0u && gfx_read_done_event_ != nil) {
                                [async_cb encodeWaitForEvent:gfx_read_done_event_ value:gfx_read_done_signal_val_];
                            }
                        }
                    }
                }

                if (need_sky_work) {
                    id<MTLComputeCommandEncoder> ienc = async_cb ? [async_cb computeCommandEncoder] : newComputeEncoder(cb);
                    if (!brdf_lut_baked_) {
                        [ienc setComputePipelineState:brdf_lut_pso_];
                        [ienc setTexture:brdf_lut_tex_ atIndex:0];
                        [ienc dispatchThreadgroups:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        brdf_lut_baked_ = true;
                        if (async_cb) async_dispatches++;
                    }
                    if (need_static_atmo) {
                        [ienc setComputePipelineState:sky_trans_lut_pso_];
                        [ienc setTexture:sky_trans_lut_tex_ atIndex:0];
                        [ienc dispatchThreadgroups:MTLSizeMake(32, 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        [ienc memoryBarrierWithScope:MTLBarrierScopeTextures];
                        [ienc setComputePipelineState:sky_ms_lut_pso_];
                        [ienc setTexture:sky_trans_lut_tex_ atIndex:0];
                        [ienc setTexture:sky_ms_lut_tex_ atIndex:1];
                        [ienc dispatchThreadgroups:MTLSizeMake(4, 4, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        [ienc memoryBarrierWithScope:MTLBarrierScopeTextures];
                        sky_atmo_static_luts_baked_ = true;
                        if (async_cb) async_dispatches += 2u;
                    }
                    if (need_aerial) {
                        [ienc setComputePipelineState:sky_aerial_lut_pso_];
                        [ienc setBuffer:frame_cb offset:0 atIndex:0];
                        [ienc setTexture:sky_trans_lut_tex_ atIndex:0];
                        [ienc setTexture:sky_ms_lut_tex_ atIndex:1];
                        [ienc setTexture:sky_aerial_lut_tex_ atIndex:2];
                        [ienc dispatchThreadgroups:MTLSizeMake(8, 8, 8) threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
                        [ienc memoryBarrierWithScope:MTLBarrierScopeTextures];
                        std::memcpy(last_aerial_sun_dir_, frame.sun_dir, sizeof(last_aerial_sun_dir_));
                        std::memcpy(last_aerial_sun_color_, frame.sun_color, sizeof(last_aerial_sun_color_));
                        std::memcpy(last_aerial_sky_color_, frame.sky_color, sizeof(last_aerial_sky_color_));
                        std::memcpy(last_aerial_cam_pos_, frame.camera_pos, sizeof(last_aerial_cam_pos_));
                        std::memcpy(last_aerial_inv_vp_, frame.inv_view_proj.m, sizeof(last_aerial_inv_vp_));
                        sky_aerial_lut_valid_ = true;
                        if (async_cb) async_dispatches++;
                    }
                    if (refresh_sky && sky_ibl_cubemap_ && sky_ibl_mip_views_[0]) {
                        [ienc setComputePipelineState:sky_ibl_bake_pso_];
                        [ienc setBuffer:frame_cb offset:0 atIndex:0];
                        [ienc setTexture:sky_ibl_mip_views_[0] atIndex:0];
                        [ienc setTexture:(sky_trans_lut_tex_ ? sky_trans_lut_tex_ : white_tex_) atIndex:1];
                        [ienc setTexture:(sky_ms_lut_tex_ ? sky_ms_lut_tex_ : white_tex_) atIndex:2];
                        [ienc dispatchThreadgroups:MTLSizeMake(8, 8, 6) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        [ienc memoryBarrierWithScope:MTLBarrierScopeTextures];
                        if (async_cb) async_dispatches++;
                        [ienc setComputePipelineState:sky_ibl_prefilter_pso_];
                        [ienc setTexture:(sky_ibl_mip0_cube_view_ ? sky_ibl_mip0_cube_view_ : sky_ibl_cubemap_) atIndex:0];
                        for (NSUInteger mip = 1; mip < 5; ++mip) {
                            if (!sky_ibl_mip_views_[mip]) continue;
                            NSUInteger msz = 64u >> mip;
                            float pp[4] = {static_cast<float>(mip) / 4.0f, 0.0f, 0.0f, 0.0f};
                            [ienc setTexture:sky_ibl_mip_views_[mip] atIndex:1];
                            [ienc setBytes:pp length:sizeof(pp) atIndex:0];
                            NSUInteger tg = std::min<NSUInteger>(msz, 8u);
                            [ienc dispatchThreads:MTLSizeMake(msz, msz, 6) threadsPerThreadgroup:MTLSizeMake(tg, tg, 1)];
                            if (async_cb) async_dispatches++;
                        }
                        std::memcpy(last_ibl_sun_, cur_sun, sizeof(cur_sun));
                        sky_ibl_valid_ = true;
                    }
                    [ienc endEncoding];
                }

                if (async_cb && need_cluster_work) {
                    const size_t cl_bytes = static_cast<size_t>(clustered_light_count_) * sizeof(GpuClusteredLight);
                    ensureSlotBuf(slot.clustered_lights_buf, cl_bytes);
                    if (slot.clustered_lights_buf) {
                        std::memcpy([slot.clustered_lights_buf contents], [clustered_lights_buf_ contents], cl_bytes);
                    }
                    uint32_t linfo[4] = {clustered_light_count_, static_cast<uint32_t>(render_w_), static_cast<uint32_t>(render_h_), 0u};
                    id<MTLComputeCommandEncoder> clenc = [async_cb computeCommandEncoder];
                    [clenc setComputePipelineState:clustered_light_cull_pso_];
                    [clenc setBuffer:frame_cb offset:0 atIndex:0];
                    [clenc setBuffer:(slot.clustered_lights_buf ? slot.clustered_lights_buf : clustered_lights_buf_) offset:0 atIndex:1];
                    [clenc setBytes:linfo length:sizeof(linfo) atIndex:2];
                    [clenc setBuffer:cluster_grid_buf_ offset:0 atIndex:3];
                    [clenc setBuffer:cluster_indices_buf_ offset:0 atIndex:4];
                    [clenc dispatchThreadgroups:MTLSizeMake(4, 3, 6) threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
                    [clenc endEncoding];
                    async_dispatches++;
                    ran_clustered_light_async = true;
                }

                if (async_cb && async_dispatches > 0u) {
                    if (@available(macOS 10.14, *)) {
                        frame_async_wait_val = ++async_compute_signal_val_;
                        [async_cb encodeSignalEvent:async_compute_event_ value:frame_async_wait_val];
                    }
                    last_async_cb_ = async_cb;
                    [async_cb commit];
                    frame_gpu_driven_stats.async_compute_active = true;
                    frame_gpu_driven_stats.async_compute_dispatches = async_dispatches;
                }
            }
            id<MTLBuffer> active_clustered_lights_buf = (ran_clustered_light_async && slot.clustered_lights_buf)
                ? slot.clustered_lights_buf : clustered_lights_buf_;
            markPass("SkyIBL_Prefilter", tp);

            // Issue #65: Pre-pack hardware-instanced model matrices BEFORE shadow passes so all shadow passes support instancing!
            std::vector<size_t> draw_inst_offsets(draws.size(), 0);
            instance_scratch_.clear();
            for (size_t di = 0; di < draws.size(); ++di) {
                const auto& item = draws[di];
                if (item.instance_models != nullptr && item.instance_count > 1) {
                    draw_inst_offsets[di] = instance_scratch_.size();
                    instance_scratch_.insert(instance_scratch_.end(),
                                             item.instance_models,
                                             item.instance_models + item.instance_count);
                }
            }
            if (!instance_scratch_.empty()) {
                size_t ibytes = sizeof(GpuMat4) * instance_scratch_.size();
                ensureSlotBuf(slot.instance_ring_buf, std::max<size_t>(ibytes, 16384u));
                std::memcpy([slot.instance_ring_buf contents], instance_scratch_.data(), ibytes);
            }

            // Helper to resolve masked shadow albedo texture + uniforms
            auto resolveMaskedShadow = [&](const RenderDrawItem& item, GpuDrawUniforms& out_u) -> id<MTLTexture> {
                out_u = item.uniforms;
                out_u.extra_params[0] = std::max(item.opacity_mask_clip, 0.01f);
                id<MTLTexture> tex = white_tex_;
                Uuid7 tid = item.custom_texture_ids[0].IsValid() ? item.custom_texture_ids[0] : item.texture_id;
                if (tid.IsValid()) {
                    auto tit = texture_cache_.find(tid);
                    if (tit != texture_cache_.end() && tit->second) {
                        tex = tit->second;
                        out_u.material_params[3] = (srgb_textures_.count(tid) > 0u) ? 2.f : 1.f;
                    }
                }
                return tex;
            };

            // Helper struct for PSO & mesh-sorted shadow draw lists (#70)
            struct ShadowDrawEntry {
                uint32_t di = 0u;
                CachedMeshBuffers* mb = nullptr;
                bool masked = false;
                bool instanced = false;
            };
            std::vector<ShadowDrawEntry> shadow_list;
            shadow_list.reserve(draws.size());
            auto sortShadowList = [&]() {
                std::sort(shadow_list.begin(), shadow_list.end(),
                          [](const ShadowDrawEntry& a, const ShadowDrawEntry& b) {
                              if (a.masked != b.masked) return !a.masked;
                              if (a.instanced != b.instanced) return !a.instanced;
                              return a.mb->vbuf < b.mb->vbuf;
                          });
            };

            // Pass 1d: Virtual Shadow Maps (VSM) Physical Atlas Rasterization (lazy allocation — 0 MB when r.Shadow.Virtual == 0)
            tp = beginPassTiming();
            VsmGpuUniformsGpu vsm_u{};
            vsm_u.params[0] = 0u;
            vsm_u.params[1] = FVioVirtualShadowMap::kPagesPerAxis;
            vsm_u.params[2] = FVioVirtualShadowMap::kPhysicalPagesPerAxis;
            vsm_u.params[3] = vsm_covers_near_cascades ? 1u : 0u;
            if (enable_vsm) {
                const uint32_t total_vsm_pages = FVioVirtualShadowMap::kClipmapLevels * FVioVirtualShadowMap::kPagesPerClipmap;
                const size_t pt_bytes = static_cast<size_t>(total_vsm_pages) * sizeof(uint32_t);
                if (!vsm_atlas_tex_) {
                    MTLTextureDescriptor* vtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                                   width:FVioVirtualShadowMap::kPhysicalAtlasRes
                                                                                                  height:FVioVirtualShadowMap::kPhysicalAtlasRes
                                                                                               mipmapped:NO];
                    vtd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                    vtd.storageMode = MTLStorageModePrivate;
                    vsm_atlas_tex_ = [device_ newTextureWithDescriptor:vtd];
                    vsm_gpu_bytes_ = static_cast<uint64_t>(FVioVirtualShadowMap::kPhysicalAtlasRes) *
                                     static_cast<uint64_t>(FVioVirtualShadowMap::kPhysicalAtlasRes) * 4ULL +
                                     static_cast<uint64_t>(pt_bytes) * (2ULL * kMaxFramesInFlight);
                    allocated_gpu_bytes_ += vsm_gpu_bytes_;
                    vsm_atlas_initialized_ = false;
                    vsm_caster_cache_.clear();
                }
                ensureSlotBuf(slot.vsm_page_table_buf, pt_bytes);
                if (!slot.vsm_page_req_buf || slot.vsm_page_req_buf.length < pt_bytes) {
                    slot.vsm_page_req_buf = [device_ newBufferWithLength:pt_bytes options:MTLResourceStorageModeShared];
                    if (slot.vsm_page_req_buf) std::memset([slot.vsm_page_req_buf contents], 0, pt_bytes);
                    slot.vsm_req_valid = false;
                }
                if (vsm_atlas_tex_ && slot.vsm_page_req_buf && slot.vsm_page_table_buf) {
                    vsm_.UpdateClipmaps(FVector(frame.camera_pos[0], frame.camera_pos[1], frame.camera_pos[2]),
                                        FVector(frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2]));

                    // Issue #133: Track dynamic shadow casters (move, spawn, remove, visibility, instanced motion,
                    // stationary skinned/morph deformation) and invalidate only affected VSM page footprints.
                    {
                        std::unordered_map<VsmCasterKey, VsmCasterRecord, VsmCasterKeyHash> cur_casters;
                        cur_casters.reserve(draws.size());
                        std::unordered_map<VsmCasterKey, uint32_t, VsmCasterKeyHash> dup_ordinals;
                        for (const auto& item : draws) {
                            if (item.translucent || !item.cast_shadow || !item.in_shadow_range) continue;
                            CachedMeshBuffers* mb = ResolveMesh(item);
                            if (!mb || !mb->vbuf || !mb->ibuf) continue;
                            VsmCasterKey base_key{item.actor_pick_id, item.mesh_id, item.first_index, item.index_count, 0u};
                            const uint32_t ord = dup_ordinals[base_key]++;
                            base_key.ordinal = ord;

                            uint64_t ch = 14695981039346656037ULL;
                            auto mixC = [&](uint64_t v) { ch ^= v; ch *= 1099511628211ULL; };
                            uint64_t mw[8];
                            std::memcpy(mw, item.uniforms.model.m, sizeof(mw));
                            for (int w = 0; w < 8; ++w) mixC(mw[w]);
                            mixC(item.geometry_revision);
                            mixC(mb->deform_revision);
                            mixC(mb->bound_asset_revision);
                            mixC((static_cast<uint64_t>(mb->vcount) << 32) | mb->icount);
                            uint32_t clip_bits = 0;
                            std::memcpy(&clip_bits, &item.opacity_mask_clip, sizeof(clip_bits));
                            mixC((static_cast<uint64_t>(item.masked ? 1u : 0u) << 32) | clip_bits);
                            if (item.masked) {
                                mixC(static_cast<uint64_t>(std::hash<Uuid7>{}(item.texture_id)));
                                mixC(static_cast<uint64_t>(std::hash<Uuid7>{}(item.custom_texture_ids[0])));
                            }
                            mixC(static_cast<uint64_t>(item.instance_count));

                            VsmCasterRecord rec{};
                            const bool is_inst = (item.instance_models != nullptr && item.instance_count > 1);
                            if (is_inst) {
                                const bool track_per_inst = (item.instance_count <= 256u);
                                if (track_per_inst) {
                                    rec.instance_bounds.reserve(item.instance_count);
                                    rec.instance_hashes.reserve(item.instance_count);
                                }
                                for (uint32_t ii = 0; ii < item.instance_count; ++ii) {
                                    uint64_t imw[8];
                                    std::memcpy(imw, item.instance_models[ii].m, sizeof(imw));
                                    uint64_t ih = 14695981039346656037ULL;
                                    for (int w = 0; w < 8; ++w) {
                                        mixC(imw[w]);
                                        ih ^= imw[w];
                                        ih *= 1099511628211ULL;
                                    }
                                    ih ^= item.geometry_revision;
                                    ih *= 1099511628211ULL;
                                    FBox ibb = TransformLocalBoxMtl(mb->local_bounds, item.instance_models[ii]);
                                    if (!ibb.IsValid) {
                                        const FVector p(item.instance_models[ii].m[12], item.instance_models[ii].m[13], item.instance_models[ii].m[14]);
                                        const double r = (item.bound_radius > 0.f) ? static_cast<double>(item.bound_radius) : 100.0;
                                        ibb = FBox(p - FVector(r, r, r), p + FVector(r, r, r));
                                    }
                                    ExpandBoxPointMtl(rec.world_bounds, ibb.Min);
                                    ExpandBoxPointMtl(rec.world_bounds, ibb.Max);
                                    if (track_per_inst) {
                                        rec.instance_bounds.push_back(ibb);
                                        rec.instance_hashes.push_back(ih);
                                    }
                                }
                            } else {
                                FBox wb = TransformLocalBoxMtl(mb->local_bounds, item.uniforms.model);
                                if (item.bound_radius > 0.0f && (!wb.IsValid || mb->is_skinned_inst)) {
                                    const FVector o(item.bound_origin[0], item.bound_origin[1], item.bound_origin[2]);
                                    const double r = static_cast<double>(item.bound_radius);
                                    ExpandBoxPointMtl(wb, o - FVector(r, r, r));
                                    ExpandBoxPointMtl(wb, o + FVector(r, r, r));
                                }
                                if (!wb.IsValid) {
                                    const FVector p(item.uniforms.model.m[12], item.uniforms.model.m[13], item.uniforms.model.m[14]);
                                    wb = FBox(p - FVector(100.0, 100.0, 100.0), p + FVector(100.0, 100.0, 100.0));
                                }
                                rec.world_bounds = wb;
                            }
                            rec.state_hash = ch;
                            cur_casters.emplace(base_key, std::move(rec));
                        }

                        if (vsm_atlas_initialized_) {
                            // 1. Removed casters (destroyed / hidden / cast_shadow disabled)
                            for (const auto& [k, prev] : vsm_caster_cache_) {
                                if (cur_casters.find(k) == cur_casters.end()) {
                                    if (!prev.instance_bounds.empty()) {
                                        for (const auto& ibb : prev.instance_bounds) vsm_.InvalidateRegion(ibb);
                                    } else {
                                        vsm_.InvalidateRegion(prev.world_bounds);
                                    }
                                }
                            }
                            // 2. Spawned or modified casters
                            for (const auto& [k, cur] : cur_casters) {
                                auto pit = vsm_caster_cache_.find(k);
                                if (pit == vsm_caster_cache_.end()) {
                                    if (!cur.instance_bounds.empty()) {
                                        for (const auto& ibb : cur.instance_bounds) vsm_.InvalidateRegion(ibb);
                                    } else {
                                        vsm_.InvalidateRegion(cur.world_bounds);
                                    }
                                } else if (pit->second.state_hash != cur.state_hash) {
                                    const auto& prev = pit->second;
                                    if (!prev.instance_hashes.empty() && !cur.instance_hashes.empty()) {
                                        const size_t nmin = std::min(prev.instance_hashes.size(), cur.instance_hashes.size());
                                        for (size_t ii = 0; ii < nmin; ++ii) {
                                            if (prev.instance_hashes[ii] != cur.instance_hashes[ii]) {
                                                vsm_.InvalidateRegion(prev.instance_bounds[ii]);
                                                vsm_.InvalidateRegion(cur.instance_bounds[ii]);
                                            }
                                        }
                                        for (size_t ii = nmin; ii < prev.instance_bounds.size(); ++ii) {
                                            vsm_.InvalidateRegion(prev.instance_bounds[ii]);
                                        }
                                        for (size_t ii = nmin; ii < cur.instance_bounds.size(); ++ii) {
                                            vsm_.InvalidateRegion(cur.instance_bounds[ii]);
                                        }
                                    } else {
                                        vsm_.InvalidateRegion(prev.world_bounds);
                                        vsm_.InvalidateRegion(cur.world_bounds);
                                    }
                                }
                            }
                        }
                        vsm_caster_cache_ = std::move(cur_casters);
                    }
                    uint32_t page_cap = vsm_atlas_initialized_ ? 12u : 32u;
                    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Virtual.MaxPagesPerFrame"))) {
                        page_cap = static_cast<uint32_t>(std::clamp(cv->GetInt(), 1, 64));
                    }
                    const uint32_t effective_page_cap = vsm_atlas_initialized_ ? std::min(page_cap, 12u) : page_cap;
                    vsm_req_scratch_.assign(total_vsm_pages, 0u);
                    if (!vsm_atlas_initialized_) {
                        for (uint32_t dy = 62u; dy < 66u; ++dy) {
                            for (uint32_t dx = 62u; dx < 66u; ++dx) {
                                vsm_req_scratch_[FVioVirtualShadowMap::FlatPageIndex(0u, dx, dy)] = 1u;
                            }
                        }
                    } else if (slot.vsm_req_valid) {
                        const uint32_t* req_ptr = static_cast<const uint32_t*>([slot.vsm_page_req_buf contents]);
                        constexpr uint32_t kPpa = FVioVirtualShadowMap::kPagesPerAxis;
                        constexpr uint32_t kPpc = FVioVirtualShadowMap::kPagesPerClipmap;
                        for (uint32_t lvl = 0u; lvl < FVioVirtualShadowMap::kClipmapLevels; ++lvl) {
                            const auto& cm = vsm_.GetClipmap(lvl);
                            if (cm.page_origin_z != slot.vsm_req_oz[lvl]) continue;
                            const int64_t dx = cm.page_origin_x - slot.vsm_req_ox[lvl];
                            const int64_t dy = cm.page_origin_y - slot.vsm_req_oy[lvl];
                            const size_t base = static_cast<size_t>(lvl) * kPpc;
                            if (dx == 0 && dy == 0) {
                                std::memcpy(vsm_req_scratch_.data() + base, req_ptr + base, kPpc * sizeof(uint32_t));
                            } else {
                                for (uint32_t vy = 0u; vy < kPpa; ++vy) {
                                    const int64_t nvy = static_cast<int64_t>(vy) + dy;
                                    if (nvy < 0 || nvy >= static_cast<int64_t>(kPpa)) continue;
                                    for (uint32_t vx = 0u; vx < kPpa; ++vx) {
                                        if (req_ptr[base + vy * kPpa + vx] == 0u) continue;
                                        const int64_t nvx = static_cast<int64_t>(vx) - dx;
                                        if (nvx >= 0 && nvx < static_cast<int64_t>(kPpa)) {
                                            vsm_req_scratch_[base + static_cast<size_t>(nvy) * kPpa + static_cast<size_t>(nvx)] = 1u;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    vsm_.ProcessPageRequests(vsm_req_scratch_, ++vsm_frame_counter_, vsm_dirty_pages_, effective_page_cap);

                    if (!vsm_atlas_initialized_ || !vsm_dirty_pages_.empty()) {
                        MTLRenderPassDescriptor* vpd = [MTLRenderPassDescriptor renderPassDescriptor];
                        vpd.depthAttachment.texture = vsm_atlas_tex_;
                        vpd.depthAttachment.loadAction = vsm_atlas_initialized_ ? MTLLoadActionLoad : MTLLoadActionClear;
                        vpd.depthAttachment.storeAction = MTLStoreActionStore;
                        vpd.depthAttachment.clearDepth = 1.0;
                        attachRenderTimestamps(vpd);

                        id<MTLRenderCommandEncoder> venc = [cb renderCommandEncoderWithDescriptor:vpd];
                        auto sphereInsideOrtho = [](const float planes[6][4], const float origin[3], float radius) -> bool {
                            if (radius <= 0.0f) return true;
                            for (int p = 0; p < 6; ++p) {
                                if (p == 4) continue; // Keep sun-side casters behind ortho near plane
                                const float d = planes[p][0] * origin[0] + planes[p][1] * origin[1] + planes[p][2] * origin[2] + planes[p][3];
                                if (d < -radius) return false;
                            }
                            return true;
                        };
                        const uint32_t max_pages = std::min<uint32_t>(static_cast<uint32_t>(vsm_dirty_pages_.size()), effective_page_cap);
                        for (uint32_t pi = 0u; pi < max_pages; ++pi) {
                            const auto& dp = vsm_dirty_pages_[pi];
                            float page_planes[6][4];
                            ExtractFrustumPlanesFromVP(dp.page_view_proj, page_planes);
                            const float min_coarse_r = (dp.clipmap_level >= 2u)
                                ? (40.0f * static_cast<float>(1u << (dp.clipmap_level - 1u))) : 0.0f;

                            shadow_list.clear();
                            for (size_t di = 0; di < draws.size(); ++di) {
                                const auto& item = draws[di];
                                if (item.translucent || !item.cast_shadow || !item.in_shadow_range) continue;
                                const bool isInst = (item.instance_models != nullptr && item.instance_count > 1 && slot.instance_ring_buf != nil);
                                if (!isInst && item.bound_radius > 0.0f) {
                                    if (min_coarse_r > 0.0f && item.bound_radius < min_coarse_r) {
                                        frame_gpu_driven_stats.vsm_draws_culled++;
                                        continue;
                                    }
                                    if (!sphereInsideOrtho(page_planes, item.bound_origin, item.bound_radius)) {
                                        frame_gpu_driven_stats.vsm_draws_culled++;
                                        continue;
                                    }
                                }
                                CachedMeshBuffers* mb = ResolveMesh(item);
                                if (!mb || !mb->vbuf || !mb->ibuf) continue;
                                shadow_list.push_back({static_cast<uint32_t>(di), mb, item.masked, isInst});
                            }
                            if (shadow_list.empty() && !vsm_atlas_initialized_) continue;

                            const NSUInteger px = static_cast<NSUInteger>(dp.physical_page_x) * FVioVirtualShadowMap::kPageSize;
                            const NSUInteger py = static_cast<NSUInteger>(dp.physical_page_y) * FVioVirtualShadowMap::kPageSize;
                            const NSUInteger ps = FVioVirtualShadowMap::kPageSize;
                            MTLViewport vp{static_cast<double>(px), static_cast<double>(py),
                                           static_cast<double>(ps), static_cast<double>(ps), 0.0, 1.0};
                            MTLScissorRect sr{px, py, ps, ps};
                            [venc setViewport:vp];
                            [venc setScissorRect:sr];

                            if (vsm_atlas_initialized_ && vsm_clear_tile_pso_ && depth_always_write_) {
                                [venc setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
                                [venc setRenderPipelineState:vsm_clear_tile_pso_];
                                [venc setDepthStencilState:depth_always_write_];
                                [venc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                            }
                            if (shadow_list.empty()) continue;

                            sortShadowList();
                            id<MTLRenderPipelineState> curVPSO = nil;
                            id<MTLBuffer> curVB = nil;
                            [venc setDepthBias:2.0f slopeScale:1.6f clamp:0.002f];
                            [venc setDepthClipMode:MTLDepthClipModeClamp];
                            [venc setDepthStencilState:depth_opaque_];
                            [venc setVertexBytes:&dp.page_view_proj length:sizeof(dp.page_view_proj) atIndex:1];
                            [venc setFragmentSamplerState:linear_sampler_ atIndex:0];
                            for (const auto& se : shadow_list) {
                                const auto& item = draws[se.di];
                                id<MTLRenderPipelineState> wantVPSO = se.masked
                                    ? (se.instanced && point_shadow_masked_instanced_pso_ ? point_shadow_masked_instanced_pso_
                                       : (point_shadow_masked_pso_ ? point_shadow_masked_pso_ : vsm_page_pso_))
                                    : (se.instanced && vsm_page_instanced_pso_ ? vsm_page_instanced_pso_ : vsm_page_pso_);
                                if (wantVPSO != curVPSO) { [venc setRenderPipelineState:wantVPSO]; curVPSO = wantVPSO; }
                                if (se.mb->vbuf != curVB) { [venc setVertexBuffer:se.mb->vbuf offset:0 atIndex:0]; curVB = se.mb->vbuf; }
                                uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= se.mb->icount)
                                    ? item.index_count : se.mb->icount;
                                uint32_t fidx = (item.first_index + icount <= se.mb->icount) ? item.first_index : 0u;
                                if (se.masked && point_shadow_masked_pso_) {
                                    GpuDrawUniforms mu;
                                    id<MTLTexture> mtex = resolveMaskedShadow(item, mu);
                                    [venc setVertexBytes:&mu length:sizeof(mu) atIndex:2];
                                    [venc setFragmentBytes:&mu length:sizeof(mu) atIndex:1];
                                    [venc setFragmentTexture:mtex atIndex:0];
                                } else {
                                    [venc setVertexBytes:&item.uniforms length:sizeof(item.uniforms) atIndex:2];
                                }
                                if (se.instanced) {
                                    [venc setVertexBuffer:slot.instance_ring_buf offset:sizeof(GpuMat4) * draw_inst_offsets[se.di] atIndex:3];
                                    [venc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                                     indexCount:icount
                                                      indexType:(se.mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                                    indexBuffer:se.mb->ibuf
                                              indexBufferOffset:static_cast<NSUInteger>(fidx) * (se.mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))
                                                  instanceCount:item.instance_count];
                                } else {
                                    [venc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                                     indexCount:icount
                                                      indexType:(se.mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                                    indexBuffer:se.mb->ibuf
                                              indexBufferOffset:static_cast<NSUInteger>(fidx) * (se.mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                                }
                                frame_gpu_driven_stats.vsm_draws_submitted++;
                            }
                        }
                        [venc endEncoding];
                        vsm_atlas_initialized_ = true;
                    }

                    const std::vector<uint32_t> pt_data = vsm_.GetPageTableData();
                    std::memcpy([slot.vsm_page_table_buf contents], pt_data.data(), pt_data.size() * sizeof(uint32_t));
                    for (uint32_t lvl = 0u; lvl < FVioVirtualShadowMap::kClipmapLevels; ++lvl) {
                        const auto& cm = vsm_.GetClipmap(lvl);
                        vsm_u.clipmap_vp[lvl] = cm.view_proj;
                        vsm_u.clipmap_extents[lvl] = cm.half_extent_cm;
                    }
                    vsm_u.params[0] = 1u;
                }
            }
            markPass("VirtualShadowMaps", tp);

            // Order-independent, deduplicated per-caster 64-bit hash (immune to camera-distance sort & multi-section split/collapse;
            // preserves Issue #133 deformation/asset-swap/index-range/instance invalidation)
            auto splitMix64 = [](uint64_t x) -> uint64_t {
                x += 0x9e3779b97f4a7c15ULL;
                x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
                x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
                return x ^ (x >> 31);
            };
            auto hashShadowCasterItem = [&](const RenderDrawItem& item) -> uint64_t {
                uint64_t h = splitMix64(static_cast<uint64_t>(std::hash<Uuid7>{}(item.mesh_id)) ^
                                        (static_cast<uint64_t>(item.geometry_revision) * 0x9e3779b97f4a7c15ULL));
                h = splitMix64(h ^ ((static_cast<uint64_t>(item.first_index) << 32) | item.index_count));
                if (CachedMeshBuffers* mb = ResolveMesh(item)) {
                    h = splitMix64(h ^ mb->deform_revision);
                    h = splitMix64(h ^ mb->bound_asset_revision);
                    h = splitMix64(h ^ ((static_cast<uint64_t>(mb->vcount) << 32) | mb->icount));
                }
                uint64_t mwords[8];
                std::memcpy(mwords, item.uniforms.model.m, sizeof(mwords));
                for (int w = 0; w < 8; ++w) h = splitMix64(h ^ mwords[w]);
                uint32_t clip_bits = 0;
                std::memcpy(&clip_bits, &item.opacity_mask_clip, sizeof(clip_bits));
                h = splitMix64(h ^ ((static_cast<uint64_t>(item.masked ? 1u : 0u) << 32) | clip_bits));
                if (item.masked) {
                    h = splitMix64(h ^ static_cast<uint64_t>(std::hash<Uuid7>{}(item.texture_id)));
                    h = splitMix64(h ^ static_cast<uint64_t>(std::hash<Uuid7>{}(item.custom_texture_ids[0])));
                }
                h = splitMix64(h ^ static_cast<uint64_t>(item.instance_count));
                if (item.instance_models != nullptr && item.instance_count > 1u) {
                    uint64_t ixor = 0u, isum = 0u;
                    for (uint32_t ii = 0u; ii < item.instance_count; ++ii) {
                        uint64_t iw[8];
                        std::memcpy(iw, item.instance_models[ii].m, sizeof(iw));
                        uint64_t ih = splitMix64(static_cast<uint64_t>(ii));
                        for (int w = 0; w < 8; ++w) ih = splitMix64(ih ^ iw[w]);
                        ixor ^= ih;
                        isum += ih;
                    }
                    h = splitMix64(h ^ ixor ^ (isum * 0x9e3779b97f4a7c15ULL));
                }
                return h;
            };
            dedup_caster_keys_.reserve(draws.size());
            const bool has_skinned_casters = !skin_dispatches.empty();

            // Pass 1: 3-Cascade 2048x2048 Directional Sun Shadow Map Depth Passes
            // Commutative deduplicated per-cascade caching + 5-plane ortho culling + PSO/mesh sorting + instancing
            tp = beginPassTiming();
            if (frame.shadow_params[0] > 0.5f && shadow_depth_tex_ && shadow_pso_) {
                auto sphereInsideOrthoCsm = [](const float planes[6][4], const float origin[3], float radius) -> bool {
                    if (radius <= 0.0f) return true;
                    for (int p = 0; p < 6; ++p) {
                        if (p == 4) continue;
                        const float d = planes[p][0] * origin[0] + planes[p][1] * origin[1] + planes[p][2] * origin[2] + planes[p][3];
                        if (d < -radius) return false;
                    }
                    return true;
                };
                const bool force_all_csm = (draws.size() <= 64u) || has_skinned_casters;
                bool cam_stationary = true;
                for (int k = 0; k < 16; ++k) {
                    if (std::fabs(frame.view_proj.m[k] - frame.prev_view_proj.m[k]) > 1e-5f) {
                        cam_stationary = false;
                        break;
                    }
                }
                const uint32_t start_cidx = vsm_covers_near_cascades ? 2u : 0u;
                for (uint32_t cidx = start_cidx; cidx < 3u; ++cidx) {
                    float cascade_planes[6][4];
                    ExtractFrustumPlanesFromVP(frame.cascade_view_proj[cidx], cascade_planes);
                    const float min_offscreen_r = (cidx == 0u) ? 15.f : ((cidx == 1u) ? 40.f : 120.f);
                    const float max_dist_sq = (cidx == 0u) ? (12000.f * 12000.f) : ((cidx == 1u) ? (24000.f * 24000.f) : (60000.f * 60000.f));

                    bool vp_same = !force_all_csm && csm_cache_valid_[cidx];
                    if (vp_same) {
                        for (int k = 0; k < 16; ++k) {
                            if (std::fabs(frame.cascade_view_proj[cidx].m[k] - csm_cache_vp_[cidx].m[k]) > 1e-5f) {
                                vp_same = false;
                                break;
                            }
                        }
                    }

                    // Order-independent deduplicated signature over casters drawn into this cascade.
                    // Small props (< min_offscreen_r) are tracked in a separate signature invalidated when
                    // the camera is stationary or a small prop moved, so spawning/destroying small props
                    // always updates shadows while camera rotation never thrashes the cache on frustum edges.
                    uint64_t xor_acc = 0u, sum_acc = 0u, cnt_acc = 0u;
                    uint64_t sxor_acc = 0u, ssum_acc = 0u, scnt_acc = 0u;
                    bool any_moved_in_cascade = false;
                    dedup_caster_keys_.clear();
                    if (cam_stationary) dedup_small_keys_.clear();
                    for (size_t di = 0; di < draws.size(); ++di) {
                        const auto& item = draws[di];
                        if (item.translucent || !item.cast_shadow || !item.in_shadow_range) continue;
                        const bool isInst = (item.instance_models != nullptr && item.instance_count > 1 && slot.instance_ring_buf != nil);
                        if (!isInst) {
                            if (cidx < 2u && item.camera_dist_sq > max_dist_sq) continue;
                            if (cidx == 1u && item.bound_radius > 0.f && item.bound_radius < 35.f && item.camera_dist_sq > (4000.f * 4000.f)) continue;
                            if (cidx == 2u && item.bound_radius > 0.f && item.bound_radius < 120.f) continue;
                            if (item.bound_radius > 0.f && !sphereInsideOrthoCsm(cascade_planes, item.bound_origin, item.bound_radius)) continue;
                        }
                        if (item.has_prev_model || item.has_skinned_prev_pos) any_moved_in_cascade = true;
                        if (!isInst && item.bound_radius > 0.f && item.bound_radius < min_offscreen_r) {
                            if (cam_stationary) {
                                const uint64_t ch = hashShadowCasterItem(item);
                                if (dedup_small_keys_.insert(ch).second) {
                                    sxor_acc ^= ch;
                                    ssum_acc += ch;
                                    ++scnt_acc;
                                }
                            }
                        } else {
                            const uint64_t ch = hashShadowCasterItem(item);
                            if (dedup_caster_keys_.insert(ch).second) {
                                xor_acc ^= ch;
                                sum_acc += ch;
                                ++cnt_acc;
                            }
                        }
                    }
                    const uint64_t casc_sig = splitMix64(xor_acc ^ (sum_acc * 0x9e3779b97f4a7c15ULL) ^ cnt_acc);
                    const uint64_t small_sig = splitMix64(sxor_acc ^ (ssum_acc * 0x9e3779b97f4a7c15ULL) ^ scnt_acc);
                    const bool small_dirty = cam_stationary && (csm_small_cache_sig_[cidx] != small_sig);
                    if (vp_same && !any_moved_in_cascade && !small_dirty && csm_cache_sig_[cidx] == casc_sig) continue;

                    shadow_list.clear();
                    for (size_t di = 0; di < draws.size(); ++di) {
                        const auto& item = draws[di];
                        if (item.translucent || !item.cast_shadow || !item.in_shadow_range) continue;
                        const bool isInst = (item.instance_models != nullptr && item.instance_count > 1 && slot.instance_ring_buf != nil);
                        if (!isInst) {
                            if (cidx < 2u && item.camera_dist_sq > max_dist_sq) continue;
                            if (cidx == 1u && item.bound_radius > 0.f && item.bound_radius < 35.f && item.camera_dist_sq > (4000.f * 4000.f)) continue;
                            if (cidx == 2u && item.bound_radius > 0.f && item.bound_radius < 120.f) continue;
                            if (item.bound_radius > 0.f && !sphereInsideOrthoCsm(cascade_planes, item.bound_origin, item.bound_radius)) continue;
                        }
                        CachedMeshBuffers* mb = ResolveMesh(item);
                        if (!mb || !mb->vbuf || !mb->ibuf) continue;
                        shadow_list.push_back({static_cast<uint32_t>(di), mb, item.masked, isInst});
                    }
                    sortShadowList();
                    csm_cache_vp_[cidx] = frame.cascade_view_proj[cidx];
                    csm_cache_sig_[cidx] = casc_sig;
                    csm_small_cache_sig_[cidx] = small_sig;
                    csm_cache_valid_[cidx] = true;

                    MTLRenderPassDescriptor* spd = [MTLRenderPassDescriptor renderPassDescriptor];
                    spd.depthAttachment.texture = shadow_depth_tex_;
                    spd.depthAttachment.slice = cidx;
                    spd.depthAttachment.loadAction = MTLLoadActionClear;
                    spd.depthAttachment.storeAction = MTLStoreActionStore;
                    spd.depthAttachment.clearDepth = 1.0;
                    attachRenderTimestamps(spd);

                    id<MTLRenderCommandEncoder> senc = [cb renderCommandEncoderWithDescriptor:spd];
                    id<MTLRenderPipelineState> curSPSO = nil;
                    id<MTLBuffer> curVB = nil;
                    [senc setDepthBias:2.0f slopeScale:1.6f clamp:0.002f];
                    [senc setDepthClipMode:MTLDepthClipModeClamp];
                    [senc setDepthStencilState:depth_opaque_];
                    [senc setVertexBuffer:frame_cb offset:0 atIndex:1];
                    [senc setVertexBytes:&cidx length:sizeof(cidx) atIndex:3];
                    [senc setFragmentSamplerState:linear_sampler_ atIndex:0];
                    for (const auto& se : shadow_list) {
                        const auto& item = draws[se.di];
                        id<MTLRenderPipelineState> wantSPSO = se.masked
                            ? (se.instanced && shadow_masked_instanced_pso_ ? shadow_masked_instanced_pso_
                               : (shadow_masked_pso_ ? shadow_masked_pso_ : shadow_pso_))
                            : (se.instanced && shadow_instanced_pso_ ? shadow_instanced_pso_ : shadow_pso_);
                        if (wantSPSO != curSPSO) { [senc setRenderPipelineState:wantSPSO]; curSPSO = wantSPSO; }
                        if (se.mb->vbuf != curVB) { [senc setVertexBuffer:se.mb->vbuf offset:0 atIndex:0]; curVB = se.mb->vbuf; }
                        uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= se.mb->icount)
                            ? item.index_count : se.mb->icount;
                        uint32_t fidx = (item.first_index + icount <= se.mb->icount) ? item.first_index : 0u;
                        if (se.masked && shadow_masked_pso_) {
                            GpuDrawUniforms mu;
                            id<MTLTexture> mtex = resolveMaskedShadow(item, mu);
                            [senc setVertexBytes:&mu length:sizeof(mu) atIndex:2];
                            [senc setFragmentBytes:&mu length:sizeof(mu) atIndex:1];
                            [senc setFragmentTexture:mtex atIndex:0];
                        } else {
                            [senc setVertexBytes:&item.uniforms length:sizeof(item.uniforms) atIndex:2];
                        }
                        if (se.instanced) {
                            [senc setVertexBuffer:slot.instance_ring_buf offset:sizeof(GpuMat4) * draw_inst_offsets[se.di] atIndex:4];
                            [senc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                             indexCount:icount
                                              indexType:(se.mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                            indexBuffer:se.mb->ibuf
                                      indexBufferOffset:static_cast<NSUInteger>(fidx) * (se.mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))
                                          instanceCount:item.instance_count];
                        } else {
                            [senc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                             indexCount:icount
                                              indexType:(se.mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                            indexBuffer:se.mb->ibuf
                                      indexBufferOffset:static_cast<NSUInteger>(fidx) * (se.mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                        }
                    }
                    [senc endEncoding];
                }
            }
            markPass("ShadowCSM_3Cascade", tp);

            // Pass 1b: 4-Slot 512x512 Local Spot Light Shadow Depth Passes (frustum culled + instanced + sorted)
            tp = beginPassTiming();
            if (local_shadow_cnt > 0u && local_shadow_depth_tex_ && local_shadow_pso_) {
                for (uint32_t sidx = 0; sidx < local_shadow_cnt; ++sidx) {
                    float spot_planes[6][4];
                    ExtractFrustumPlanesFromVP(frame.spot_shadow_vp[sidx], spot_planes);
                    shadow_list.clear();
                    for (size_t di = 0; di < draws.size(); ++di) {
                        const auto& item = draws[di];
                        if (item.translucent || !item.cast_shadow) continue;
                        const bool isInst = (item.instance_models != nullptr && item.instance_count > 1 && slot.instance_ring_buf != nil);
                        if (!isInst && item.bound_radius > 0.f &&
                            !IsSphereInsideFrustumPlanes(spot_planes, item.bound_origin, item.bound_radius)) {
                            continue;
                        }
                        CachedMeshBuffers* mb = ResolveMesh(item);
                        if (!mb || !mb->vbuf || !mb->ibuf) continue;
                        shadow_list.push_back({static_cast<uint32_t>(di), mb, item.masked, isInst});
                    }
                    sortShadowList();

                    MTLRenderPassDescriptor* lpd = [MTLRenderPassDescriptor renderPassDescriptor];
                    lpd.depthAttachment.texture = local_shadow_depth_tex_;
                    lpd.depthAttachment.slice = sidx;
                    lpd.depthAttachment.loadAction = MTLLoadActionClear;
                    lpd.depthAttachment.storeAction = MTLStoreActionStore;
                    lpd.depthAttachment.clearDepth = 1.0;
                    attachRenderTimestamps(lpd);

                    id<MTLRenderCommandEncoder> lenc = [cb renderCommandEncoderWithDescriptor:lpd];
                    id<MTLRenderPipelineState> curLPSO = nil;
                    id<MTLBuffer> curVB = nil;
                    [lenc setDepthBias:1.5f slopeScale:1.5f clamp:0.002f];
                    [lenc setDepthStencilState:depth_opaque_];
                    [lenc setVertexBuffer:frame_cb offset:0 atIndex:1];
                    [lenc setVertexBytes:&sidx length:sizeof(sidx) atIndex:3];
                    [lenc setFragmentSamplerState:linear_sampler_ atIndex:0];
                    for (const auto& se : shadow_list) {
                        const auto& item = draws[se.di];
                        id<MTLRenderPipelineState> wantLPSO = se.masked
                            ? (se.instanced && local_shadow_masked_instanced_pso_ ? local_shadow_masked_instanced_pso_
                               : (local_shadow_masked_pso_ ? local_shadow_masked_pso_ : local_shadow_pso_))
                            : (se.instanced && local_shadow_instanced_pso_ ? local_shadow_instanced_pso_ : local_shadow_pso_);
                        if (wantLPSO != curLPSO) { [lenc setRenderPipelineState:wantLPSO]; curLPSO = wantLPSO; }
                        if (se.mb->vbuf != curVB) { [lenc setVertexBuffer:se.mb->vbuf offset:0 atIndex:0]; curVB = se.mb->vbuf; }
                        uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= se.mb->icount)
                            ? item.index_count : se.mb->icount;
                        uint32_t fidx = (item.first_index + icount <= se.mb->icount) ? item.first_index : 0u;
                        if (se.masked && local_shadow_masked_pso_) {
                            GpuDrawUniforms mu;
                            id<MTLTexture> mtex = resolveMaskedShadow(item, mu);
                            [lenc setVertexBytes:&mu length:sizeof(mu) atIndex:2];
                            [lenc setFragmentBytes:&mu length:sizeof(mu) atIndex:1];
                            [lenc setFragmentTexture:mtex atIndex:0];
                        } else {
                            [lenc setVertexBytes:&item.uniforms length:sizeof(item.uniforms) atIndex:2];
                        }
                        if (se.instanced) {
                            [lenc setVertexBuffer:slot.instance_ring_buf offset:sizeof(GpuMat4) * draw_inst_offsets[se.di] atIndex:4];
                            [lenc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                             indexCount:icount
                                              indexType:(se.mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                            indexBuffer:se.mb->ibuf
                                      indexBufferOffset:static_cast<NSUInteger>(fidx) * (se.mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))
                                          instanceCount:item.instance_count];
                        } else {
                            [lenc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                             indexCount:icount
                                              indexType:(se.mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                            indexBuffer:se.mb->ibuf
                                      indexBufferOffset:static_cast<NSUInteger>(fidx) * (se.mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                        }
                    }
                    [lenc endEncoding];
                }
            }
            markPass("ShadowLocalSpots", tp);

            // Pass 1b2: Omnidirectional Point-Light Shadow Cubemaps (per-slot commutative deduplicated caching!)
            tp = beginPassTiming();
            const uint32_t point_shadow_cnt = std::min<uint32_t>(
                static_cast<uint32_t>(std::max(0.f, point_shadow_info_.near_far_cnt[2])), 4u);
            if (point_shadow_cnt > 0u && point_shadow_cube_tex_ && point_shadow_pso_) {
                const bool force_all_pt = (draws.size() <= 64u) || has_skinned_casters;
                std::vector<uint32_t> slot_casters;
                slot_casters.reserve(draws.size());
                for (uint32_t pslot = 0; pslot < point_shadow_cnt; ++pslot) {
                    const float lpx = point_shadow_info_.pos_radius[pslot][0];
                    const float lpy = point_shadow_info_.pos_radius[pslot][1];
                    const float lpz = point_shadow_info_.pos_radius[pslot][2];
                    const float lrad = std::max(point_shadow_info_.pos_radius[pslot][3], 1.0f);

                    bool pos_same = !force_all_pt && point_shadow_slot_valid_[pslot] &&
                                    (std::memcmp(point_shadow_slot_pos_rad_[pslot], point_shadow_info_.pos_radius[pslot], sizeof(float) * 4u) == 0);
                    uint64_t xor_acc = 0u, sum_acc = 0u, cnt_acc = 0u;
                    bool any_moved = false;
                    dedup_caster_keys_.clear();
                    slot_casters.clear();
                    for (size_t di = 0; di < draws.size(); ++di) {
                        const auto& item = draws[di];
                        if (item.translucent || !item.cast_shadow) continue;
                        const bool isInst = (item.instance_models != nullptr && item.instance_count > 1 && slot.instance_ring_buf != nil);
                        if (!isInst && !force_all_pt && item.bound_radius > 0.f && item.bound_radius < 15.f) continue;
                        if (!isInst && item.bound_radius > 0.f) {
                            const float dx = item.bound_origin[0] - lpx;
                            const float dy = item.bound_origin[1] - lpy;
                            const float dz = item.bound_origin[2] - lpz;
                            const float rsum = lrad + item.bound_radius;
                            if (dx * dx + dy * dy + dz * dz > rsum * rsum) continue;
                        }
                        if (item.has_prev_model || item.has_skinned_prev_pos) any_moved = true;
                        const uint64_t ch = hashShadowCasterItem(item);
                        if (dedup_caster_keys_.insert(ch).second) {
                            xor_acc ^= ch;
                            sum_acc += ch;
                            ++cnt_acc;
                        }
                        slot_casters.push_back(static_cast<uint32_t>(di));
                    }
                    const uint64_t slot_sig = splitMix64(xor_acc ^ (sum_acc * 0x9e3779b97f4a7c15ULL) ^ cnt_acc);
                    if (pos_same && !any_moved && point_shadow_slot_sig_[pslot] == slot_sig) continue;

                    point_shadow_slot_valid_[pslot] = true;
                    point_shadow_slot_sig_[pslot] = slot_sig;
                    std::memcpy(point_shadow_slot_pos_rad_[pslot], point_shadow_info_.pos_radius[pslot], sizeof(float) * 4u);

                    for (uint32_t face = 0; face < 6u; ++face) {
                        float face_planes[6][4];
                        ExtractFrustumPlanesFromVP(point_shadow_mats_.face_vp[pslot][face], face_planes);
                        shadow_list.clear();
                        for (uint32_t di : slot_casters) {
                            const auto& item = draws[di];
                            const bool isInst = (item.instance_models != nullptr && item.instance_count > 1 && slot.instance_ring_buf != nil);
                            if (!isInst && item.bound_radius > 0.f &&
                                !IsSphereInsideFrustumPlanes(face_planes, item.bound_origin, item.bound_radius)) {
                                continue;
                            }
                            CachedMeshBuffers* mb = ResolveMesh(item);
                            if (!mb || !mb->vbuf || !mb->ibuf) continue;
                            shadow_list.push_back({di, mb, item.masked, isInst});
                        }
                        sortShadowList();

                        MTLRenderPassDescriptor* ppd = [MTLRenderPassDescriptor renderPassDescriptor];
                        ppd.depthAttachment.texture = point_shadow_cube_tex_;
                        ppd.depthAttachment.slice = pslot * 6u + face;
                        ppd.depthAttachment.loadAction = MTLLoadActionClear;
                        ppd.depthAttachment.storeAction = MTLStoreActionStore;
                        ppd.depthAttachment.clearDepth = 1.0;
                        attachRenderTimestamps(ppd);

                        id<MTLRenderCommandEncoder> penc = [cb renderCommandEncoderWithDescriptor:ppd];
                        id<MTLRenderPipelineState> curPPSO = nil;
                        id<MTLBuffer> curVB = nil;
                        [penc setDepthBias:1.5f slopeScale:1.5f clamp:0.002f];
                        [penc setDepthStencilState:depth_opaque_];
                        [penc setVertexBytes:&point_shadow_mats_.face_vp[pslot][face] length:sizeof(GpuMat4) atIndex:1];
                        [penc setFragmentSamplerState:linear_sampler_ atIndex:0];
                        for (const auto& se : shadow_list) {
                            const auto& item = draws[se.di];
                            id<MTLRenderPipelineState> wantPPSO = se.masked
                                ? (se.instanced && point_shadow_masked_instanced_pso_ ? point_shadow_masked_instanced_pso_
                                   : (point_shadow_masked_pso_ ? point_shadow_masked_pso_ : point_shadow_pso_))
                                : (se.instanced && point_shadow_instanced_pso_ ? point_shadow_instanced_pso_ : point_shadow_pso_);
                            if (wantPPSO != curPPSO) { [penc setRenderPipelineState:wantPPSO]; curPPSO = wantPPSO; }
                            if (se.mb->vbuf != curVB) { [penc setVertexBuffer:se.mb->vbuf offset:0 atIndex:0]; curVB = se.mb->vbuf; }
                            uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= se.mb->icount)
                                ? item.index_count : se.mb->icount;
                            uint32_t fidx = (item.first_index + icount <= se.mb->icount) ? item.first_index : 0u;
                            if (se.masked && point_shadow_masked_pso_) {
                                GpuDrawUniforms mu;
                                id<MTLTexture> mtex = resolveMaskedShadow(item, mu);
                                [penc setVertexBytes:&mu length:sizeof(mu) atIndex:2];
                                [penc setFragmentBytes:&mu length:sizeof(mu) atIndex:1];
                                [penc setFragmentTexture:mtex atIndex:0];
                            } else {
                                [penc setVertexBytes:&item.uniforms length:sizeof(item.uniforms) atIndex:2];
                            }
                            if (se.instanced) {
                                [penc setVertexBuffer:slot.instance_ring_buf offset:sizeof(GpuMat4) * draw_inst_offsets[se.di] atIndex:3];
                                [penc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                                 indexCount:icount
                                                  indexType:(se.mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                                indexBuffer:se.mb->ibuf
                                          indexBufferOffset:static_cast<NSUInteger>(fidx) * (se.mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))
                                              instanceCount:item.instance_count];
                            } else {
                                [penc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                                 indexCount:icount
                                                  indexType:(se.mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                                indexBuffer:se.mb->ibuf
                                          indexBufferOffset:static_cast<NSUInteger>(fidx) * (se.mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                            }
                        }
                        [penc endEncoding];
                    }
                }
            }
            markPass("ShadowPointCubes", tp);

            // Pass 1c: 3D Clustered Forward+ Dynamic Light Culling (skipped on main queue when already dispatched on async_compute_queue_)
            tp = beginPassTiming();
            if (!ran_clustered_light_async && clustered_light_count_ > 0u && clustered_light_cull_pso_ &&
                clustered_lights_buf_ && cluster_grid_buf_ && cluster_indices_buf_) {
                uint32_t linfo[4] = {clustered_light_count_, static_cast<uint32_t>(render_w_), static_cast<uint32_t>(render_h_), 0u};
                id<MTLComputeCommandEncoder> cenc = newComputeEncoder(cb);
                [cenc setComputePipelineState:clustered_light_cull_pso_];
                [cenc setBuffer:frame_cb offset:0 atIndex:0];
                [cenc setBuffer:clustered_lights_buf_ offset:0 atIndex:1];
                [cenc setBytes:linfo length:sizeof(linfo) atIndex:2];
                [cenc setBuffer:cluster_grid_buf_ offset:0 atIndex:3];
                [cenc setBuffer:cluster_indices_buf_ offset:0 atIndex:4];
                [cenc dispatchThreadgroups:MTLSizeMake(4, 3, 6) threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
                [cenc endEncoding];
            }
            markPass("ClusteredLightCull", tp);

            // Pass 2: Compact 2-Target Hybrid HDR MRT Geometry Pass
            //   2A: Sky + Opaque Pass (clears hdr_color_tex_, normal_rough_tex_, depth_tex_)
            //   2A-VisBuf: Persistent-Pool GPU-Driven Visibility Buffer (HW ICB + 64-bit Atomic SW Rasterizer)
            //   2B: If any translucent items exist -> lazy copy targets + Translucent Pass with screen-space refraction
            struct IndirectPsoBucket {
                id<MTLRenderPipelineState> pso = nil;
                uint32_t start = 0u;
                uint32_t count = 0u;
            };
            std::vector<IndirectPsoBucket> indirect_buckets;
            uint32_t indirect_draw_count = 0u;
            std::vector<id<MTLResource>> indirect_vs_resources;
            std::vector<id<MTLResource>> indirect_fs_resources;
            id<MTLBuffer> active_vsm_pt_buf = (vsm_u.params[0] != 0u && slot.vsm_page_table_buf)
                ? slot.vsm_page_table_buf : dummy_vsm_page_table_buf_;
            IndirectCullUniformsExGpu phase2_cull_u{};
            bool visbuf_ran = false;
            uint32_t frame_vb_total_meshlets = 0u;
            std::vector<id<MTLResource>> rt_blas_res;
            const bool rt_tlas_ready = (((aaa_flags & 64u) != 0u) && (rt_tlas_ != nil));
            if (rt_tlas_ready) {
                rt_blas_res.reserve(rt_blas_cache_.size() + rt_submesh_blas_cache_.size());
                for (const auto& [bid, blas] : rt_blas_cache_) {
                    if (blas) rt_blas_res.push_back(blas);
                }
                for (const auto& [skey, sblas] : rt_submesh_blas_cache_) {
                    if (sblas) rt_blas_res.push_back(sblas);
                }
                if (!rt_instance_meta_buf_) {
                    GpuRtInstanceMeta fallback_meta{};
                    rt_instance_meta_buf_ = [device_ newBufferWithBytes:&fallback_meta
                                                                 length:sizeof(GpuRtInstanceMeta)
                                                                options:MTLResourceStorageModeShared];
                }
                if (!rt_instance_geom_buf_) {
                    GpuRtInstanceGeomGpu fallback_geom{};
                    if (@available(macOS 13.0, *)) {
                        fallback_geom.albedo_tex = white_tex_ ? white_tex_.gpuResourceID._impl : 0ULL;
                    }
                    rt_instance_geom_buf_ = [device_ newBufferWithBytes:&fallback_geom
                                                                 length:sizeof(GpuRtInstanceGeomGpu)
                                                                options:MTLResourceStorageModeShared];
                }
            }

            // Prepare unified ReSTIR DI local light buffer (explicit UploadRestirLights or auto-packed from frame/clustered lights)
            uint32_t active_restir_light_count = 0u;
            const bool want_restir_di_flag = rt_tlas_ready && !rt_diag_enabled_ &&
                                             ((aaa_flags & kRhiAaaFlagRtRestirDI) != 0u) &&
                                             (rt_restir_di_temporal_pso_ != nil) &&
                                             (rt_restir_di_spatial_shade_pso_ != nil) &&
                                             (rt_restir_di_denoise_pso_ != nil) &&
                                             (rt_direct_resolve_pso_ != nil) &&
                                             (restir_lights_buf_ != nil);
            if (want_restir_di_flag) {
                if (restir_lights_explicit_) {
                    active_restir_light_count = restir_light_count_;
                } else {
                    std::vector<GpuClusteredLight> auto_rl;
                    const float sh_on = (frame.shadow_params[0] > 0.5f) ? 1.0f : 0.0f;
                    if (clustered_light_count_ > 0u && clustered_lights_buf_) {
                        auto_rl.resize(clustered_light_count_);
                        std::memcpy(auto_rl.data(), [clustered_lights_buf_ contents],
                                    clustered_light_count_ * sizeof(GpuClusteredLight));
                        for (auto& cl : auto_rl) {
                            if (cl.type_cos_inner[2] == 0.0f && sh_on > 0.5f) cl.type_cos_inner[2] = 1.0f;
                            if (cl.type_cos_inner[3] <= 0.0f) cl.type_cos_inner[3] = 8.0f;
                        }
                    } else {
                        const uint32_t pl_n = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, frame.post_params[3])), 16u);
                        for (uint32_t i = 0u; i < pl_n; ++i) {
                            GpuClusteredLight cl{};
                            std::memcpy(cl.pos_radius, frame.point_lights[i].pos_radius, 16);
                            std::memcpy(cl.color_inten, frame.point_lights[i].color_inten, 16);
                            cl.type_cos_inner[0] = 0.0f;
                            cl.type_cos_inner[2] = sh_on;
                            cl.type_cos_inner[3] = 8.0f;
                            auto_rl.push_back(cl);
                        }
                        const uint32_t sl_n = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, frame.cascade_splits[3])), 8u);
                        for (uint32_t i = 0u; i < sl_n; ++i) {
                            GpuClusteredLight cl{};
                            std::memcpy(cl.pos_radius, frame.spot_lights[i].pos_radius, 16);
                            std::memcpy(cl.color_inten, frame.spot_lights[i].color_inten, 16);
                            std::memcpy(cl.dir_cos_outer, frame.spot_lights[i].dir_cos_outer, 16);
                            cl.type_cos_inner[0] = 1.0f;
                            cl.type_cos_inner[1] = frame.spot_lights[i].cos_inner_pad[0];
                            cl.type_cos_inner[2] = sh_on;
                            cl.type_cos_inner[3] = 8.0f;
                            auto_rl.push_back(cl);
                        }
                        const uint32_t rl_n = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, frame.fog_color[3])), 4u);
                        for (uint32_t i = 0u; i < rl_n; ++i) {
                            GpuClusteredLight cl{};
                            std::memcpy(cl.pos_radius, frame.rect_lights[i].pos_radius, 16);
                            std::memcpy(cl.color_inten, frame.rect_lights[i].color_inten, 16);
                            const float* rw = frame.rect_lights[i].right_width;
                            const float* uh = frame.rect_lights[i].up_height;
                            float nx = rw[1] * uh[2] - rw[2] * uh[1];
                            float ny = rw[2] * uh[0] - rw[0] * uh[2];
                            float nz = rw[0] * uh[1] - rw[1] * uh[0];
                            const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
                            if (nl > 1e-5f) { nx /= nl; ny /= nl; nz /= nl; } else { nx = 0.0f; ny = 0.0f; nz = -1.0f; }
                            cl.dir_cos_outer[0] = nx;
                            cl.dir_cos_outer[1] = ny;
                            cl.dir_cos_outer[2] = nz;
                            cl.dir_cos_outer[3] = rw[3];
                            cl.type_cos_inner[0] = 2.0f;
                            cl.type_cos_inner[1] = uh[3];
                            cl.type_cos_inner[2] = sh_on;
                            cl.type_cos_inner[3] = static_cast<float>(i);
                            auto_rl.push_back(cl);
                        }
                    }
                    active_restir_light_count = static_cast<uint32_t>(std::min<size_t>(auto_rl.size(), 1024u));
                    if (active_restir_light_count > 0u) {
                        std::memcpy([restir_lights_buf_ contents], auto_rl.data(),
                                    active_restir_light_count * sizeof(GpuClusteredLight));
                    }
                }
            }
            const bool enable_rt_soft_sun = rt_tlas_ready && !rt_diag_enabled_ &&
                                            ((aaa_flags & kRhiAaaFlagRtSoftShadows) != 0u) &&
                                            (frame.shadow_params[0] > 0.5f) &&
                                            (rt_soft_sun_shadow_pso_ != nil) &&
                                            (rt_soft_sun_shadow_denoise_pso_ != nil) &&
                                            (rt_direct_resolve_pso_ != nil) &&
                                            (sun_direct_tex_ != nil);
            const bool enable_restir_di = want_restir_di_flag && (active_restir_light_count > 0u);
            const uint32_t frame_rt_seq = (rt_tlas_ != nil) ? (++rt_frame_counter_) : rt_frame_counter_;

            bool ran_vel_pass = false;
            tp = beginPassTiming();
            {
                float frame_frustum[6][4];
                ExtractFrustumPlanesFromVP(frame.view_proj, frame_frustum);
                const float vp_y_row_len = std::sqrt(frame.view_proj.m[1] * frame.view_proj.m[1] +
                                                     frame.view_proj.m[5] * frame.view_proj.m[5] +
                                                     frame.view_proj.m[9] * frame.view_proj.m[9]);
                const float proj_y_scale = std::max(0.1f, vp_y_row_len) * static_cast<float>(render_h_) * 0.5f;
                const uint32_t rt_active_bit = (((aaa_flags & 64u) != 0u) && (rt_tlas_ != nil) && (rt_trace_pso_ != nil)) ? 1u : 0u;
                const uint32_t rt_decoupled_bit = (rt_active_bit != 0u && !rt_diag_enabled_ && (rt_refl_ao_pso_ != nil)) ? 2u : 0u;
                const uint32_t rt_soft_sun_bit = enable_rt_soft_sun ? 4u : 0u;
                const uint32_t rt_restir_di_bit = enable_restir_di ? 8u : 0u;
                uint32_t cluster_info_u[4] = {clustered_light_count_, static_cast<uint32_t>(render_w_), static_cast<uint32_t>(render_h_),
                                              rt_active_bit | rt_decoupled_bit | rt_soft_sun_bit | rt_restir_di_bit};
                id<MTLTexture> active_vsm_atlas = (vsm_u.params[0] != 0u && vsm_atlas_tex_) ? vsm_atlas_tex_ : dummy_vsm_atlas_tex_;
                id<MTLTexture> active_point_shadow = (point_shadow_cnt > 0u && point_shadow_cube_tex_)
                    ? point_shadow_cube_tex_ : dummy_point_shadow_cube_tex_;
                const bool sc_active = (surface_cache_u_.bounds_min[3] > 0.5f) && (probe_sh_tex_[0] != nil);

                bool has_translucent = false;
                for (const auto& item : draws) {
                    if (item.translucent) { has_translucent = true; break; }
                }

                // Pass 1d: GPU-Driven Indirect Draw Culling & PSO-Bucketed MTLIndirectCommandBuffer Encoding (r.GpuDriven.IndirectDraw)
                // Central default (1) is registered once in ConsoleManagerState (src/engine/world.cpp); read live value.
                bool enable_gpu_indirect = true;
                if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) {
                    enable_gpu_indirect = (cv->GetInt() != 0);
                }
                std::vector<uint8_t> handled_by_indirect(draws.size(), 0u);
                std::vector<uint8_t> handled_by_visbuf(draws.size(), 0u);

                // Issues #59/#71/#72 + Phase 4A: 1024-Slot Bindless Visibility Buffer, Cluster LOD Selection & LRU Pool Compaction
                constexpr uint32_t kMaxVisBufTextures = 1024u;
                std::vector<GpuVisBufDrawDescCpu> visbuf_draws_cpu;
                std::vector<id<MTLTexture>> visbuf_tex_table;
                std::unordered_map<const void*, uint32_t> visbuf_tex_slot_map;
                auto registerVisBufTex = [&](id<MTLTexture> t) -> uint32_t {
                    if (!t) return 0u;
                    const void* key = (__bridge const void*)t;
                    auto it = visbuf_tex_slot_map.find(key);
                    if (it != visbuf_tex_slot_map.end()) return it->second;
                    if (visbuf_tex_table.size() >= kMaxVisBufTextures) return 0u;
                    uint32_t tslot = static_cast<uint32_t>(visbuf_tex_table.size());
                    visbuf_tex_slot_map[key] = tslot;
                    visbuf_tex_table.push_back(t);
                    return tslot;
                };
                auto countNewVisBufTexSlots = [&](id<MTLTexture> t0, id<MTLTexture> t1, id<MTLTexture> t2) -> uint32_t {
                    uint32_t add = 0u;
                    id<MTLTexture> arr[3] = {t0, t1, t2};
                    for (int i = 0; i < 3; ++i) {
                        if (!arr[i]) continue;
                        const void* k = (__bridge const void*)arr[i];
                        if (visbuf_tex_slot_map.find(k) != visbuf_tex_slot_map.end()) continue;
                        bool dup = false;
                        for (int j = 0; j < i; ++j) {
                            if (arr[j] && ((__bridge const void*)arr[j] == k)) { dup = true; break; }
                        }
                        if (!dup) add++;
                    }
                    return add;
                };
                registerVisBufTex(white_tex_);

                // Safe LRU pool reset-compaction when persistent pool nears capacity or accumulates stale/LRU entries
                // (ARC keeps old pool buffers alive for any in-flight command buffers with zero CPU stall, and
                // checking live_recent vs total prevents per-frame thrashing on active >4M-vertex scenes!)
                constexpr uint32_t kVisBufPoolMaxVerts    = 4u * 1024u * 1024u;
                constexpr uint32_t kVisBufPoolMaxMeshlets = 512u * 1024u;
                constexpr uint64_t kVisBufPoolLruAge      = 60u;
                if (visbuf_enabled_ && (visbuf_pool_verts_count_ > 0u || visbuf_pool_meshlets_count_ > 0u)) {
                    uint32_t live_recent_verts = 0u;
                    uint32_t live_recent_meshlets = 0u;
                    uint32_t expired_entries = 0u;
                    for (const auto& [mid, alloc] : visbuf_pool_map_) {
                        if (this_frame_seq <= alloc.last_used_frame + kVisBufPoolLruAge) {
                            live_recent_verts += alloc.vert_count;
                            live_recent_meshlets += alloc.meshlet_count;
                        } else {
                            expired_entries++;
                        }
                    }
                    const uint32_t dead_verts = (visbuf_pool_verts_count_ > live_recent_verts)
                        ? (visbuf_pool_verts_count_ - live_recent_verts) : 0u;
                    const uint32_t dead_meshlets = (visbuf_pool_meshlets_count_ > live_recent_meshlets)
                        ? (visbuf_pool_meshlets_count_ - live_recent_meshlets) : 0u;
                    const bool over_cap_reclaimable =
                        (visbuf_pool_verts_count_ > kVisBufPoolMaxVerts && dead_verts >= (visbuf_pool_verts_count_ / 8u)) ||
                        (visbuf_pool_meshlets_count_ > kVisBufPoolMaxMeshlets && dead_meshlets >= (visbuf_pool_meshlets_count_ / 8u));
                    const bool stale_churn_reclaimable =
                        (visbuf_pool_stale_erases_ >= 32u && dead_verts > 0u) ||
                        (expired_entries >= 32u && dead_verts >= 65536u);
                    if (over_cap_reclaimable || stale_churn_reclaimable) {
                        visbuf_pool_map_.clear();
                        visbuf_pool_verts_buf_ = nil;
                        visbuf_pool_meshlets_buf_ = nil;
                        visbuf_pool_mverts_buf_ = nil;
                        visbuf_pool_mtris_buf_ = nil;
                        visbuf_pool_verts_count_ = 0u;
                        visbuf_pool_meshlets_count_ = 0u;
                        visbuf_pool_mverts_count_ = 0u;
                        visbuf_pool_mtris_count_ = 0u;
                        visbuf_pool_stale_erases_ = 0u;
                        visbuf_pool_compactions_++;
                    }
                }

                struct PendingVisBufPoolAppend {
                    const CachedMeshletMesh* mesh = nullptr;
                    VisBufPoolAlloc alloc{};
                };
                std::vector<PendingVisBufPoolAppend> pending_vb_appends;
                uint32_t vb_total_meshlets = 0u;
                uint32_t vb_draws_rerouted_overflow = 0u;
                uint32_t vb_meshlets_rerouted_overflow = 0u;

                if (visbuf_enabled_) {
                    EnsureVisBufTargets();
                }
                const bool visbuf_ready = visbuf_enabled_ && visbuf_build_tasks_pso_ && visbuf_clear_pso_ &&
                                          visbuf_sw_raster_pso_ && visbuf_shade_pso_ && visbuf_hw_pso_ &&
                                          visbuf_hw_icb_ && visbuf_hw_icb_arg_buf_ &&
                                          visbuf_hw_id_tex_ && visbuf_resolved_depth_tex_ && visbuf_sw_vis64_buf_ &&
                                          rt_recv_tex_ && sky_ibl_cubemap_ && brdf_lut_tex_;
                if (visbuf_ready) {
                    for (size_t di = 0; di < draws.size(); ++di) {
                        const auto& item = draws[di];
                        // Issue #121: Restrict VisBuf to verified standard opaque materials; route special material
                        // families (water/hair/foliage/particles, masked, translucent/glass, custom graphs, instanced,
                        // detail-modulator) to the full graphics path until each has its own verified response.
                        if (item.shadow_only || item.translucent || item.masked ||
                            item.custom_shader_id.IsValid() ||
                            (item.instance_models != nullptr && item.instance_count > 1) ||
                            item.uniforms.material_flags[2] > 0.5f ||
                            item.uniforms.base_color[3] < 0.99f ||
                            item.uniforms.material_flags[3] > 1.5f) {
                            continue;
                        }
                        const Uuid7& ml_id = item.meshlet_id.IsValid() ? item.meshlet_id : item.mesh_id;
                        auto mit = meshlet_cache_.find(ml_id);
                        if (mit == meshlet_cache_.end() || mit->second.meshlet_count == 0u ||
                            !mit->second.vbuf || !mit->second.meshlet_buf ||
                            !mit->second.meshlet_vert_buf || !mit->second.meshlet_tri_buf) continue;
                        const CachedMeshletMesh& cm = mit->second;

                        // Issue #126: Reserve conservative capacity before transferring a draw to VisBuf.
                        // If accepting this draw could exceed the 65,536-task queue capacity (in HW, SW, or mixed),
                        // keep the ENTIRE draw on the ordinary opaque path (zero dropped meshlets, zero CPU readback).
                        if (cm.meshlet_count > kMaxVisBufTasks ||
                            vb_total_meshlets > kMaxVisBufTasks - cm.meshlet_count) {
                            vb_draws_rerouted_overflow++;
                            vb_meshlets_rerouted_overflow += cm.meshlet_count;
                            continue;
                        }

                        // Resolve draw textures first and ensure they fit in the 1024-slot bindless table
                        id<MTLTexture> cand_alb = nil;
                        id<MTLTexture> cand_norm = nil;
                        id<MTLTexture> cand_mra = nil;
                        if (item.texture_id.IsValid()) {
                            auto tit = texture_cache_.find(item.texture_id);
                            if (tit != texture_cache_.end() && tit->second) cand_alb = tit->second;
                        }
                        if (item.normal_texture_id.IsValid()) {
                            auto nit = texture_cache_.find(item.normal_texture_id);
                            if (nit != texture_cache_.end() && nit->second) cand_norm = nit->second;
                        }
                        if (item.roughness_texture_id.IsValid()) {
                            auto rtit = texture_cache_.find(item.roughness_texture_id);
                            if (rtit != texture_cache_.end() && rtit->second) cand_mra = rtit->second;
                        }
                        if (visbuf_tex_table.size() + countNewVisBufTexSlots(cand_alb, cand_norm, cand_mra) > kMaxVisBufTextures) {
                            vb_draws_rerouted_overflow++;
                            vb_meshlets_rerouted_overflow += cm.meshlet_count;
                            continue;
                        }

                        VisBufPoolAlloc pa{};
                        auto pit = visbuf_pool_map_.find(ml_id);
                        if (pit == visbuf_pool_map_.end()) {
                            pa.vert_off = visbuf_pool_verts_count_;
                            pa.meshlet_off = visbuf_pool_meshlets_count_;
                            pa.mvert_off = visbuf_pool_mverts_count_;
                            pa.mtri_off = visbuf_pool_mtris_count_;
                            pa.vert_count = cm.vert_count;
                            pa.meshlet_count = cm.meshlet_count;
                            pa.last_used_frame = this_frame_seq;
                            visbuf_pool_verts_count_ += cm.vert_count;
                            visbuf_pool_meshlets_count_ += cm.meshlet_count;
                            visbuf_pool_mverts_count_ += cm.meshlet_vert_count;
                            visbuf_pool_mtris_count_ += cm.meshlet_tri_count;
                            visbuf_pool_map_[ml_id] = pa;
                            pending_vb_appends.push_back({&cm, pa});
                        } else {
                            pit->second.last_used_frame = this_frame_seq;
                            pa = pit->second;
                        }

                        GpuVisBufDrawDescCpu dd{};
                        dd.model = item.uniforms.model;
                        dd.base_color[0] = item.uniforms.base_color[0];
                        dd.base_color[1] = item.uniforms.base_color[1];
                        dd.base_color[2] = item.uniforms.base_color[2];
                        dd.base_color[3] = item.uniforms.base_color[3];
                        // Issue #59: Exact material_params[0]=roughness, [1]=metallic, [2]=wet, [3]=actor_pick_id
                        dd.mat_params[0] = item.uniforms.material_params[0];
                        dd.mat_params[1] = item.uniforms.material_params[1];
                        dd.mat_params[2] = item.uniforms.material_params[2];
                        dd.mat_params[3] = static_cast<float>(item.actor_pick_id);
                        // Issue #59/#121: Dedicated emissive_params (z=vcol_mode from material_flags[3], NOT mat_type!)
                        dd.emissive_params[0] = item.uniforms.extra_params[2];
                        dd.emissive_params[1] = item.uniforms.extra_params[3];
                        dd.emissive_params[2] = item.uniforms.material_flags[3];
                        dd.emissive_params[3] = 0.0f;
                        // Phase 4A: World-space object bounding sphere for watertight draw-level cluster LOD cut
                        if (item.bound_radius > 0.0f) {
                            dd.bound_center_radius[0] = item.bound_origin[0];
                            dd.bound_center_radius[1] = item.bound_origin[1];
                            dd.bound_center_radius[2] = item.bound_origin[2];
                            dd.bound_center_radius[3] = item.bound_radius;
                        } else {
                            const float lcx = cm.local_bound_center[0], lcy = cm.local_bound_center[1], lcz = cm.local_bound_center[2];
                            dd.bound_center_radius[0] = dd.model.m[0] * lcx + dd.model.m[4] * lcy + dd.model.m[8] * lcz + dd.model.m[12];
                            dd.bound_center_radius[1] = dd.model.m[1] * lcx + dd.model.m[5] * lcy + dd.model.m[9] * lcz + dd.model.m[13];
                            dd.bound_center_radius[2] = dd.model.m[2] * lcx + dd.model.m[6] * lcy + dd.model.m[10] * lcz + dd.model.m[14];
                            auto colL = [&](int c) {
                                float x = dd.model.m[c * 4 + 0], y = dd.model.m[c * 4 + 1], z = dd.model.m[c * 4 + 2];
                                return std::sqrt(x * x + y * y + z * z);
                            };
                            const float ms = std::max({colL(0), colL(1), colL(2), 1e-4f});
                            dd.bound_center_radius[3] = cm.lod_bound_radius * ms;
                        }
                        dd.mesh_offsets[0] = pa.vert_off;
                        dd.mesh_offsets[1] = pa.meshlet_off;
                        dd.mesh_offsets[2] = pa.mvert_off;
                        dd.mesh_offsets[3] = pa.mtri_off;

                        uint32_t alb_slot = 0u;
                        if (cand_alb) {
                            alb_slot = registerVisBufTex(cand_alb);
                            if (srgb_textures_.count(item.texture_id) > 0u) dd.emissive_params[3] = 1.0f;
                        }
                        uint32_t norm_slot = 0u;
                        if (cand_norm) norm_slot = registerVisBufTex(cand_norm);
                        uint32_t mra_slot = 0u;
                        uint32_t rough_pack_mode = 0u;
                        if (cand_mra) {
                            mra_slot = registerVisBufTex(cand_mra);
                            if (mra_slot > 0u) {
                                const float mf = item.uniforms.material_flags[1];
                                if (mf > 4.5f)      rough_pack_mode = 5u;
                                else if (mf > 3.5f) rough_pack_mode = 4u;
                                else if (mf > 2.5f) rough_pack_mode = 3u;
                                else if (mf > 1.5f) rough_pack_mode = 2u;
                                else                rough_pack_mode = 1u;
                            }
                        }
                        // Phase 4A: Rich material feature bitmask for per-tile binning
                        // bit0=standard_opaque, bit1=albedo_tex, bit2=normal_map, bit3=emissive, bit4=metallic/clearcoat
                        uint32_t feat_mask = 1u;
                        if (alb_slot > 0u) feat_mask |= (1u << 1u);
                        if (norm_slot > 0u) feat_mask |= (1u << 2u);
                        if (dd.emissive_params[0] > 0.001f) feat_mask |= (1u << 3u);
                        if (dd.mat_params[1] > 0.05f || mra_slot > 0u || dd.mat_params[2] > 0.05f) feat_mask |= (1u << 4u);

                        dd.tex_indices[0] = alb_slot;
                        dd.tex_indices[1] = norm_slot;
                        dd.tex_indices[2] = mra_slot;
                        dd.tex_indices[3] = feat_mask;
                        dd.meshlet_range[0] = cm.meshlet_count;
                        dd.meshlet_range[1] = vb_total_meshlets;
                        dd.meshlet_range[2] = rough_pack_mode;
                        dd.meshlet_range[3] = std::max(1u, cm.lod_count);
                        vb_total_meshlets += cm.meshlet_count;
                        visbuf_draws_cpu.push_back(dd);
                        handled_by_visbuf[di] = 1u;
                    }
                    frame_visbuf_stats.tasks_capacity = kMaxVisBufTasks;
                    frame_visbuf_stats.tasks_accepted_meshlets = vb_total_meshlets;
                    frame_visbuf_stats.draws_rerouted_overflow = vb_draws_rerouted_overflow;
                    frame_visbuf_stats.meshlets_rerouted_overflow = vb_meshlets_rerouted_overflow;
                    frame_visbuf_stats.bindless_texture_count = (visbuf_tex_table.size() > 1u)
                        ? static_cast<uint32_t>(visbuf_tex_table.size() - 1u) : 0u;
                    frame_visbuf_stats.pool_compactions = visbuf_pool_compactions_;
                }

                id<MTLTexture> active_rvt_pt = (rvt_u_.dims_enabled[3] != 0u && rvt_page_table_tex_) ? rvt_page_table_tex_ : dummy_rvt_pt_tex_;
                id<MTLTexture> active_rvt_atlas = (rvt_u_.dims_enabled[3] != 0u && rvt_physical_atlas_tex_) ? rvt_physical_atlas_tex_ : white_tex_;
                if (@available(macOS 13.0, *)) {
                    if (enable_gpu_indirect && (!indirect_cmd_buf_ || !indirect_encode_pbr_pso_ || !pbr_indirect_opaque_pso_)) {
                        static bool logged_ind_missing = false;
                        if (!logged_ind_missing) {
                            logged_ind_missing = true;
                            Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Warning,
                                "GPU-driven indirect path unavailable: icb=" + std::to_string(indirect_cmd_buf_ != nil) +
                                " enc_pso=" + std::to_string(indirect_encode_pbr_pso_ != nil) +
                                " pbr_pso=" + std::to_string(pbr_indirect_opaque_pso_ != nil));
                        }
                    }
                    if (enable_gpu_indirect && indirect_cmd_buf_ && indirect_encode_pbr_pso_ && pbr_indirect_opaque_pso_) {
                        indirect_records_scratch_.clear();
                        indirect_mesh_refs_scratch_.clear();
                        indirect_uniforms_scratch_.clear();
                        indirect_tex_indices_scratch_.clear();
                        indirect_tex_handles_scratch_.clear();
                        indirect_custom_params_scratch_.clear();
                        std::unordered_map<const void*, uint32_t> tex_slot_map;
                        std::unordered_set<const void*> seen_vs_res;
                        auto registerBindlessTex = [&](id<MTLTexture> t) -> uint32_t {
                            if (!t) t = white_tex_;
                            const void* key = (__bridge const void*)t;
                            auto it = tex_slot_map.find(key);
                            if (it != tex_slot_map.end()) return it->second;
                            uint32_t idx = static_cast<uint32_t>(indirect_tex_handles_scratch_.size());
                            tex_slot_map[key] = idx;
                            indirect_tex_handles_scratch_.push_back(t.gpuResourceID._impl);
                            indirect_fs_resources.push_back(t);
                            return idx;
                        };
                        registerBindlessTex(white_tex_);

                        struct PendingIndirectEntry {
                            id<MTLRenderPipelineState> pso = nil;
                            size_t draw_idx = 0;
                            bool is_custom = false;
                            bool is_masked = false;
                        };
                        std::vector<PendingIndirectEntry> pending_entries;
                        pending_entries.reserve(draws.size());
                        for (size_t di = 0; di < draws.size() && pending_entries.size() < 16384u; ++di) {
                            const auto& item = draws[di];
                            if (item.shadow_only || item.translucent) continue;
                            if (handled_by_visbuf[di]) continue;
                            if (item.instance_models != nullptr && item.instance_count > 1) continue;
                            const Uuid7& ml_id_ind = item.meshlet_id.IsValid() ? item.meshlet_id : item.mesh_id;
                            if (item.use_meshlet_shader && meshlet_pbr_pso_ && meshlet_cache_.find(ml_id_ind) != meshlet_cache_.end()) continue;
                            const bool draw_needs_discard = item.masked || (item.uniforms.extra_params[0] > 0.0f) ||
                                                            (item.uniforms.material_flags[2] > 3.5f) ||
                                                            (item.uniforms.base_color[3] < 0.99f);
                            id<MTLRenderPipelineState> target_pso = (draw_needs_discard && pbr_indirect_masked_pso_)
                                ? pbr_indirect_masked_pso_ : pbr_indirect_opaque_pso_;
                            bool is_custom = false;
                            if (item.custom_shader_id.IsValid()) {
                                std::lock_guard<std::mutex> lk(custom_pso_mutex_);
                                auto ciit = custom_material_indirect_psos_.find(item.custom_shader_id);
                                if (ciit != custom_material_indirect_psos_.end() && ciit->second) {
                                    target_pso = ciit->second;
                                    is_custom = true;
                                } else {
                                    auto cit = custom_material_psos_.find(item.custom_shader_id);
                                    if (cit != custom_material_psos_.end() && cit->second) continue;
                                }
                            }
                            CachedMeshBuffers* mb = ResolveMesh(item);
                            if (!mb || !mb->vbuf || !mb->ibuf) continue;
                            uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= mb->icount)
                                ? item.index_count : mb->icount;
                            if (icount < 3u) continue;
                            pending_entries.push_back({target_pso, di, is_custom, draw_needs_discard});
                        }

                        // Sort non-masked HSR opaque PSOs strictly before masked PSOs so opaque depth occludes cutouts!
                        std::stable_sort(pending_entries.begin(), pending_entries.end(),
                                         [](const PendingIndirectEntry& a, const PendingIndirectEntry& b) {
                                             if (a.is_masked != b.is_masked) return !a.is_masked;
                                             return (__bridge const void*)a.pso < (__bridge const void*)b.pso;
                                         });

                        for (const auto& pe : pending_entries) {
                            const size_t di = pe.draw_idx;
                            const auto& item = draws[di];
                            CachedMeshBuffers* mb = ResolveMesh(item);
                            if (!mb || !mb->vbuf || !mb->ibuf) continue;
                            uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= mb->icount)
                                ? item.index_count : mb->icount;
                            uint32_t fidx = (item.first_index + icount <= mb->icount) ? item.first_index : 0u;

                            id<MTLTexture> tex = white_tex_;
                            id<MTLTexture> norm_tex = white_tex_;
                            id<MTLTexture> rough_tex = white_tex_;
                            GpuDrawUniforms u = item.uniforms;
                            if (item.texture_id.IsValid()) {
                                auto tit = texture_cache_.find(item.texture_id);
                                if (tit != texture_cache_.end() && tit->second) {
                                    tex = tit->second;
                                    u.material_params[3] = (srgb_textures_.count(item.texture_id) > 0u) ? 2.f : 1.f;
                                }
                            }
                            if (item.normal_texture_id.IsValid()) {
                                auto nit = texture_cache_.find(item.normal_texture_id);
                                if (nit != texture_cache_.end() && nit->second) {
                                    norm_tex = nit->second;
                                    u.material_flags[0] = 1.f;
                                }
                            }
                            if (item.roughness_texture_id.IsValid()) {
                                auto rit = texture_cache_.find(item.roughness_texture_id);
                                if (rit != texture_cache_.end() && rit->second) {
                                    rough_tex = rit->second;
                                    if (u.material_flags[1] < 0.5f) u.material_flags[1] = 1.f;
                                }
                            }
                            if (pe.is_custom && item.custom_texture_ids[0].IsValid()) {
                                auto c0 = texture_cache_.find(item.custom_texture_ids[0]);
                                if (c0 != texture_cache_.end() && c0->second) {
                                    tex = c0->second;
                                    u.material_params[3] = (srgb_textures_.count(item.custom_texture_ids[0]) > 0u) ? 2.f : 1.f;
                                }
                            }
                            if (item.masked) u.extra_params[0] = std::max(item.opacity_mask_clip, 0.01f);

                            uint32_t persistent_slot = 0u;
                            if (item.mesh_id.IsValid()) {
                                auto ps_it = persistent_scene_slots_.find(item.mesh_id);
                                if (ps_it == persistent_scene_slots_.end()) {
                                    persistent_slot = static_cast<uint32_t>(persistent_scene_slots_.size());
                                    persistent_scene_slots_.emplace(item.mesh_id, persistent_slot);
                                } else {
                                    persistent_slot = ps_it->second;
                                }
                            }

                            GpuIndirectDrawRecord rec{};
                            rec.model = u.model;
                            rec.bound_center_radius[0] = item.bound_origin[0];
                            rec.bound_center_radius[1] = item.bound_origin[1];
                            rec.bound_center_radius[2] = item.bound_origin[2];
                            rec.bound_center_radius[3] = item.bound_radius;
                            rec.first_index = fidx;
                            rec.index_count = icount;
                            rec.base_vertex = 0;
                            rec.mesh_slot = persistent_slot;

                            GpuIndirectMeshRefGpu mref{};
                            mref.vbuf = mb->vbuf.gpuAddress;
                            mref.ibuf32 = mb->use_16bit_indices ? 0ULL : mb->ibuf.gpuAddress;
                            mref.ibuf16 = mb->use_16bit_indices ? mb->ibuf.gpuAddress : 0ULL;
                            mref.use_16bit = mb->use_16bit_indices ? 1u : 0u;
                            mref.pad0 = 0u;

                            GpuIndirectTexIndicesGpu ti{};
                            ti.albedo_idx = registerBindlessTex(tex);
                            ti.normal_idx = registerBindlessTex(norm_tex);
                            ti.rough_idx = registerBindlessTex(rough_tex);
                            ti.flags = pe.is_custom ? 1u : 0u;
                            ti.custom_tex[0] = ti.albedo_idx;
                            for (uint32_t tslot = 1u; tslot < RenderDrawItem::kMaxCustomMaterialTextures; ++tslot) {
                                id<MTLTexture> ctex = white_tex_;
                                if (pe.is_custom && item.custom_texture_ids[tslot].IsValid()) {
                                    auto ct = texture_cache_.find(item.custom_texture_ids[tslot]);
                                    if (ct != texture_cache_.end() && ct->second) ctex = ct->second;
                                }
                                ti.custom_tex[tslot] = registerBindlessTex(ctex);
                            }

                            if (seen_vs_res.insert((__bridge const void*)mb->vbuf).second) indirect_vs_resources.push_back(mb->vbuf);
                            if (seen_vs_res.insert((__bridge const void*)mb->ibuf).second) indirect_vs_resources.push_back(mb->ibuf);

                            const uint32_t cmd_slot = static_cast<uint32_t>(indirect_records_scratch_.size());
                            if (indirect_buckets.empty() || indirect_buckets.back().pso != pe.pso) {
                                indirect_buckets.push_back({pe.pso, cmd_slot, 1u});
                            } else {
                                indirect_buckets.back().count++;
                            }

                            indirect_records_scratch_.push_back(rec);
                            indirect_mesh_refs_scratch_.push_back(mref);
                            indirect_uniforms_scratch_.push_back(u);
                            indirect_tex_indices_scratch_.push_back(ti);
                            indirect_custom_params_scratch_.push_back(item.custom_mat_params);
                            handled_by_indirect[di] = 1u;
                        }

                        indirect_draw_count = static_cast<uint32_t>(indirect_records_scratch_.size());
                        if (indirect_draw_count > 0u) {
                            ensureSlotBuf(slot.indirect_records_buf, indirect_draw_count * sizeof(GpuIndirectDrawRecord));
                            ensureSlotBuf(slot.indirect_mesh_refs_buf, indirect_draw_count * sizeof(GpuIndirectMeshRefGpu));
                            ensureSlotBuf(slot.indirect_uniforms_buf, indirect_draw_count * sizeof(GpuDrawUniforms));
                            ensureSlotBuf(slot.indirect_tex_indices_buf, indirect_draw_count * sizeof(GpuIndirectTexIndicesGpu));
                            ensureSlotBuf(slot.indirect_custom_params_buf, indirect_draw_count * sizeof(GpuCustomMaterialParams));
                            ensureSlotBuf(slot.indirect_tex_arg_buf, std::max<size_t>(indirect_tex_handles_scratch_.size(), 1u) * sizeof(uint64_t));
                            ensureSlotBuf(slot.indirect_counts_buf, 4u * sizeof(uint32_t));
                            ensureSlotBuf(slot.indirect_occluded_buf, 16384u * sizeof(uint32_t), MTLResourceStorageModePrivate);
                            ensureSlotBuf(slot.indirect_occluded_cnt_buf, 4u * sizeof(uint32_t));
                            ensureSlotBuf(slot.phase2_dispatch_args_buf, 4u * sizeof(uint32_t));
                            ensureSlotBuf(slot.hiz_refresh_args_buf, 48u * sizeof(uint32_t));
                            ensureSlotBuf(slot.mpc_uniforms_buf, sizeof(GpuMpcUniforms));
                            std::memcpy([slot.mpc_uniforms_buf contents], &mpc_uniforms_, sizeof(GpuMpcUniforms));

                            struct alignas(16) IndirectSceneArgsGpu {
                                uint64_t clustered_lights;
                                uint64_t cluster_grid;
                                uint64_t cluster_indices;
                                uint64_t vsm_page_table;
                                uint64_t bindless_tex;
                                uint64_t tex_indices;
                                uint64_t custom_params;
                                uint64_t mpc_ptr;
                                uint64_t shadow_arr;
                                uint64_t local_shadow_arr;
                                uint64_t scene_color_tex;
                                uint64_t scene_depth_tex;
                                uint64_t vsm_atlas_tex;
                                uint64_t sky_ibl_cubemap;
                                uint64_t brdf_lut;
                                uint64_t point_shadow_arr;
                                uint64_t probe_sh0_tex;
                                uint64_t probe_sh1_tex;
                                uint64_t probe_sh2_tex;
                                uint64_t probe_sh3_tex;
                                uint64_t rvt_page_table_tex;
                                uint64_t rvt_physical_atlas_tex;
                                uint64_t sky_aerial_lut;
                                alignas(16) uint32_t cluster_info[4]; // Matches MSL uint4 (16-byte aligned!)
                                VsmGpuUniformsGpu vsm_u;
                                GpuPointShadowInfo point_shadow_u;
                                SurfaceCacheGpuUniformsGpu surface_cache_u;
                                GpuRvtUniforms rvt_u;
                            };
                            static_assert(offsetof(IndirectSceneArgsGpu, cluster_info) % 16 == 0,
                                          "IndirectSceneArgsGpu::cluster_info must match 16-byte MSL uint4 alignment");
                            ensureSlotBuf(slot.indirect_scene_args_buf, sizeof(IndirectSceneArgsGpu));

                            std::memcpy([slot.indirect_records_buf contents], indirect_records_scratch_.data(),
                                        indirect_draw_count * sizeof(GpuIndirectDrawRecord));
                            std::memcpy([slot.indirect_mesh_refs_buf contents], indirect_mesh_refs_scratch_.data(),
                                        indirect_draw_count * sizeof(GpuIndirectMeshRefGpu));
                            std::memcpy([slot.indirect_uniforms_buf contents], indirect_uniforms_scratch_.data(),
                                        indirect_draw_count * sizeof(GpuDrawUniforms));
                            std::memcpy([slot.indirect_tex_indices_buf contents], indirect_tex_indices_scratch_.data(),
                                        indirect_draw_count * sizeof(GpuIndirectTexIndicesGpu));
                            std::memcpy([slot.indirect_custom_params_buf contents], indirect_custom_params_scratch_.data(),
                                        indirect_draw_count * sizeof(GpuCustomMaterialParams));
                            std::memcpy([slot.indirect_tex_arg_buf contents], indirect_tex_handles_scratch_.data(),
                                        indirect_tex_handles_scratch_.size() * sizeof(uint64_t));

                            const uint32_t zeros[4] = {0u, 0u, 0u, 0u};
                            const uint32_t init_p2_args[4] = {0u, 1u, 1u, 0u};
                            std::memcpy([slot.indirect_counts_buf contents], zeros, sizeof(zeros));
                            std::memcpy([slot.indirect_occluded_cnt_buf contents], zeros, sizeof(zeros));
                            std::memcpy([slot.phase2_dispatch_args_buf contents], init_p2_args, sizeof(init_p2_args));
                            std::memset([slot.hiz_refresh_args_buf contents], 0, 48u * sizeof(uint32_t));

                            id<MTLTexture> ind_point_shadow = (point_shadow_cnt > 0u && point_shadow_cube_tex_)
                                ? point_shadow_cube_tex_ : dummy_point_shadow_cube_tex_;
                            const bool ind_sc_active = (surface_cache_u_.bounds_min[3] > 0.5f) && (probe_sh_tex_[0] != nil);
                            id<MTLTexture> ind_ibl = sky_ibl_cubemap_ ? sky_ibl_cubemap_ : dummy_sky_cubemap_;
                            id<MTLTexture> ind_brdf = brdf_lut_tex_ ? brdf_lut_tex_ : white_tex_;
                            id<MTLTexture> ind_sh0 = ind_sc_active ? probe_sh_tex_[0] : dummy_probe_sh0_tex_;
                            id<MTLTexture> ind_sh1 = ind_sc_active ? probe_sh_tex_[1] : dummy_probe_sh_zero_tex_;
                            id<MTLTexture> ind_sh2 = ind_sc_active ? probe_sh_tex_[2] : dummy_probe_sh_zero_tex_;
                            id<MTLTexture> ind_sh3 = ind_sc_active ? probe_sh_tex_[3] : dummy_probe_sh_zero_tex_;

                            IndirectSceneArgsGpu sargs{};
                            sargs.clustered_lights = active_clustered_lights_buf ? active_clustered_lights_buf.gpuAddress : 0ULL;
                            sargs.cluster_grid = cluster_grid_buf_ ? cluster_grid_buf_.gpuAddress : 0ULL;
                            sargs.cluster_indices = cluster_indices_buf_ ? cluster_indices_buf_.gpuAddress : 0ULL;
                            sargs.vsm_page_table = active_vsm_pt_buf ? active_vsm_pt_buf.gpuAddress : 0ULL;
                            sargs.bindless_tex = slot.indirect_tex_arg_buf.gpuAddress;
                            sargs.tex_indices = slot.indirect_tex_indices_buf.gpuAddress;
                            sargs.custom_params = slot.indirect_custom_params_buf.gpuAddress;
                            sargs.mpc_ptr = slot.mpc_uniforms_buf ? slot.mpc_uniforms_buf.gpuAddress : 0ULL;
                            sargs.shadow_arr = shadow_depth_tex_.gpuResourceID._impl;
                            sargs.local_shadow_arr = local_shadow_depth_tex_.gpuResourceID._impl;
                            sargs.scene_color_tex = white_tex_.gpuResourceID._impl;
                            sargs.scene_depth_tex = dummy_vsm_atlas_tex_.gpuResourceID._impl;
                            sargs.vsm_atlas_tex = active_vsm_atlas.gpuResourceID._impl;
                            sargs.sky_ibl_cubemap = ind_ibl.gpuResourceID._impl;
                            sargs.brdf_lut = ind_brdf.gpuResourceID._impl;
                            sargs.point_shadow_arr = ind_point_shadow.gpuResourceID._impl;
                            sargs.probe_sh0_tex = ind_sh0.gpuResourceID._impl;
                            sargs.probe_sh1_tex = ind_sh1.gpuResourceID._impl;
                            sargs.probe_sh2_tex = ind_sh2.gpuResourceID._impl;
                            sargs.probe_sh3_tex = ind_sh3.gpuResourceID._impl;
                            sargs.rvt_page_table_tex = active_rvt_pt.gpuResourceID._impl;
                            sargs.rvt_physical_atlas_tex = active_rvt_atlas.gpuResourceID._impl;
                            id<MTLTexture> ind_aerial = sky_aerial_lut_tex_ ? sky_aerial_lut_tex_ : dummy_probe_sh_zero_tex_;
                            sargs.sky_aerial_lut = ind_aerial.gpuResourceID._impl;
                            std::memcpy(sargs.cluster_info, cluster_info_u, sizeof(cluster_info_u));
                            sargs.vsm_u = vsm_u;
                            sargs.point_shadow_u = point_shadow_info_;
                            sargs.surface_cache_u = surface_cache_u_;
                            sargs.rvt_u = rvt_u_;
                            std::memcpy([slot.indirect_scene_args_buf contents], &sargs, sizeof(sargs));

                            for (id<MTLTexture> stex : {shadow_depth_tex_, local_shadow_depth_tex_, white_tex_,
                                                        dummy_vsm_atlas_tex_, active_vsm_atlas, ind_ibl, ind_brdf,
                                                        ind_point_shadow, ind_sh0, ind_sh1, ind_sh2, ind_sh3,
                                                        active_rvt_pt, active_rvt_atlas, ind_aerial}) {
                                if (stex) indirect_fs_resources.push_back(stex);
                            }

                            if (!indirect_encode_arg_buf_ && indirect_cmd_buf_) {
                                const uint64_t icb_rid = indirect_cmd_buf_.gpuResourceID._impl;
                                indirect_encode_arg_buf_ = [device_ newBufferWithBytes:&icb_rid
                                                                                length:sizeof(uint64_t)
                                                                               options:MTLResourceStorageModeShared];
                            }
                            if (!indirect_encode_arg_buf_phase2_ && indirect_cmd_buf_phase2_) {
                                const uint64_t icb_rid2 = indirect_cmd_buf_phase2_.gpuResourceID._impl;
                                indirect_encode_arg_buf_phase2_ = [device_ newBufferWithBytes:&icb_rid2
                                                                                       length:sizeof(uint64_t)
                                                                                      options:MTLResourceStorageModeShared];
                            }

                            if (indirect_encode_arg_buf_) {
                                id<MTLBlitCommandEncoder> iblit = [cb blitCommandEncoder];
                                [iblit resetCommandsInBuffer:indirect_cmd_buf_ withRange:NSMakeRange(0, indirect_draw_count)];
                                if (indirect_cmd_buf_phase2_) {
                                    [iblit resetCommandsInBuffer:indirect_cmd_buf_phase2_ withRange:NSMakeRange(0, indirect_draw_count)];
                                }
                                [iblit endEncoding];

                                // Issue #61: Phase-1 Hi-Z tests previous-frame Hi-Z using frame.prev_view_proj (Phase-2 rescues disocclusions & cuts)
                                IndirectCullUniformsExGpu cu{};
                                std::memcpy(cu.frustum_planes, frame_frustum, sizeof(frame_frustum));
                                const bool use_prev_hiz = (taa_initialized_ && hiz_valid_ && hiz_tex_ && !camera_cut);
                                cu.view_proj = use_prev_hiz ? frame.prev_view_proj : frame.view_proj;
                                cu.screen_dims[0] = static_cast<float>(render_w_);
                                cu.screen_dims[1] = static_cast<float>(render_h_);
                                cu.screen_dims[2] = static_cast<float>(hiz_mip_count_);
                                cu.screen_dims[3] = 0.0f;
                                cu.record_count = indirect_draw_count;
                                cu.hiz_enabled = use_prev_hiz ? 1u : 0u;
                                cu.pad0 = static_cast<uint32_t>((render_w_ + 15) / 16);
                                cu.pad1 = static_cast<uint32_t>((render_h_ + 15) / 16);
                                phase2_cull_u = cu;
                                phase2_cull_u.view_proj = frame.view_proj;

                                id<MTLComputeCommandEncoder> icenc = newComputeEncoder(cb);
                                [icenc setComputePipelineState:indirect_encode_pbr_pso_];
                                [icenc setBuffer:slot.indirect_records_buf offset:0 atIndex:0];
                                [icenc setBuffer:slot.indirect_mesh_refs_buf offset:0 atIndex:1];
                                [icenc setBuffer:slot.indirect_uniforms_buf offset:0 atIndex:2];
                                [icenc setBytes:&cu length:sizeof(cu) atIndex:3];
                                [icenc setBuffer:frame_cb offset:0 atIndex:4];
                                [icenc setBuffer:slot.indirect_scene_args_buf offset:0 atIndex:5];
                                [icenc setBuffer:slot.indirect_counts_buf offset:0 atIndex:6];
                                [icenc setBuffer:indirect_encode_arg_buf_ offset:0 atIndex:7];
                                [icenc setBuffer:slot.indirect_occluded_buf offset:0 atIndex:8];
                                [icenc setBuffer:slot.indirect_occluded_cnt_buf offset:0 atIndex:9];
                                [icenc setBuffer:slot.phase2_dispatch_args_buf offset:0 atIndex:10];
                                [icenc setTexture:(hiz_tex_ ? hiz_tex_ : white_tex_) atIndex:0];
                                [icenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                                [icenc useResource:indirect_cmd_buf_ usage:MTLResourceUsageWrite];
                                const NSUInteger groups = (indirect_draw_count + 63u) / 64u;
                                [icenc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                [icenc endEncoding];

                                frame_gpu_driven_stats.indirect_submitted = indirect_draw_count;
                                frame_gpu_driven_stats.indirect_buckets = static_cast<uint32_t>(indirect_buckets.size());
                                frame_gpu_driven_stats.persistent_scene_slots = static_cast<uint32_t>(persistent_scene_slots_.size());
                            } else {
                                indirect_draw_count = 0u;
                                indirect_buckets.clear();
                                std::fill(handled_by_indirect.begin(), handled_by_indirect.end(), 0u);
                            }
                        }
                    }
                }

                // Pre-Pass2a GPU Compute Cluster-Group Meshlet Compaction -> drawMeshThreadgroupsWithIndirectBuffer
                // Issue #102: Complete draws / complete valid LOD cuts, unified compacted+direct budget, regular indexed fallback!
                struct CompactedMeshletDraw {
                    GpuMeshletDrawParamsGpu mp{};
                    id<MTLBuffer> vis_ids_buf = nil;
                    id<MTLBuffer> vis_args_buf = nil;
                    uint32_t group_count = 0u;
                };
                constexpr uint32_t kMaxVisIdsPerDraw = 16384u;
                const bool hiz_temporal_valid = (taa_initialized_ && hiz_valid_ && hiz_tex_ && !camera_cut);
                uint32_t max_meshlets_per_pass = 12000u;
                if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.MaxMeshletsPerPass"))) {
                    max_meshlets_per_pass = static_cast<uint32_t>(std::clamp(cv->GetInt(), 0, 65536));
                }
                uint32_t pass_meshlet_budget_used = 0u;
                float err_px_global = 1.5f;
                if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.ScreenErrorPx"))) {
                    err_px_global = std::clamp(cv->GetFloat(), 0.25f, 16.0f);
                }

                auto computeWorstCaseCutMeshlets = [&](const CachedMeshletMesh& mc, const RenderDrawItem& item,
                                                       float& out_max_s, float out_world_c[3]) -> uint32_t {
                    const GpuDrawUniforms& u = item.uniforms;
                    auto colLen = [&](int c) {
                        float x = u.model.m[c * 4 + 0], y = u.model.m[c * 4 + 1], z = u.model.m[c * 4 + 2];
                        return std::sqrt(x * x + y * y + z * z);
                    };
                    out_max_s = std::max({colLen(0), colLen(1), colLen(2), 1e-4f});
                    const float lcx = mc.local_bound_center[0], lcy = mc.local_bound_center[1], lcz = mc.local_bound_center[2];
                    out_world_c[0] = u.model.m[0] * lcx + u.model.m[4] * lcy + u.model.m[8] * lcz + u.model.m[12];
                    out_world_c[1] = u.model.m[1] * lcx + u.model.m[5] * lcy + u.model.m[9] * lcz + u.model.m[13];
                    out_world_c[2] = u.model.m[2] * lcx + u.model.m[6] * lcy + u.model.m[10] * lcz + u.model.m[14];

                    if (mc.has_untracked_lod || mc.meshlet_count == 0u) return mc.meshlet_count;
                    const float dx = out_world_c[0] - frame.camera_pos[0];
                    const float dy = out_world_c[1] - frame.camera_pos[1];
                    const float dz = out_world_c[2] - frame.camera_pos[2];
                    const float center_dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const float world_r = mc.lod_bound_radius * out_max_s;
                    const float dist_min_safe = std::max(1.0f, (center_dist - world_r) * 0.99f);
                    const float dist_max_safe = std::max(1.0f, (center_dist + world_r) * 1.01f + 1.0f);

                    uint32_t needed = 0u;
                    for (uint32_t li = 0u; li < mc.lod_count && li < CachedMeshletMesh::kMaxMeshletLods; ++li) {
                        const uint32_t lcnt = mc.lod_meshlet_counts[li];
                        if (lcnt == 0u) continue;
                        const float min_err_px = (mc.lod_min_err[li] * out_max_s * proj_y_scale) / dist_max_safe;
                        const float max_parent_px = (mc.lod_max_parent_err[li] >= 1e20f)
                            ? 1e30f : ((mc.lod_max_parent_err[li] * out_max_s * proj_y_scale) / dist_min_safe);
                        if (min_err_px <= err_px_global && max_parent_px > err_px_global) {
                            needed += lcnt;
                        }
                    }
                    return (needed > 0u) ? needed : mc.meshlet_count;
                };

                std::vector<int32_t> meshlet_compact_slot(draws.size(), -1);
                std::vector<uint8_t> meshlet_fallback_to_indexed(draws.size(), 0u);
                std::vector<CompactedMeshletDraw> compacted_meshlet_draws;
                if (meshlet_cull_compact_pso_ && meshlet_pbr_pso_) {
                    for (size_t di = 0; di < draws.size(); ++di) {
                        const auto& item = draws[di];
                        if (item.shadow_only || item.translucent || handled_by_indirect[di] || handled_by_visbuf[di] || !item.use_meshlet_shader) continue;
                        const Uuid7& ml_id = item.meshlet_id.IsValid() ? item.meshlet_id : item.mesh_id;
                        auto mit = meshlet_cache_.find(ml_id);
                        if (mit == meshlet_cache_.end() || mit->second.meshlet_count == 0u || !mit->second.vbuf || !mit->second.group_buf) continue;
                        const auto& mc = mit->second;

                        float max_s = 1.0f;
                        float world_c[3] = {0.f, 0.f, 0.f};
                        const uint32_t needed = computeWorstCaseCutMeshlets(mc, item, max_s, world_c);
                        const uint32_t remaining = (max_meshlets_per_pass > pass_meshlet_budget_used)
                            ? (max_meshlets_per_pass - pass_meshlet_budget_used) : 0u;

                        uint32_t alloc_meshlets = 0u;
                        bool force_single_lod = false;
                        uint32_t forced_lod_level = 0u;

                        if (needed > 0u && needed <= remaining && needed <= kMaxVisIdsPerDraw) {
                            alloc_meshlets = needed;
                        } else {
                            // Cannot fit full valid cut in remaining budget or per-draw ID storage:
                            // keep a 100% complete surface via the regular indexed path whenever available!
                            CachedMeshBuffers* indexed_fb = ResolveMesh(item);
                            if (indexed_fb && indexed_fb->vbuf && indexed_fb->ibuf) {
                                meshlet_fallback_to_indexed[di] = 1u;
                                frame_gpu_driven_stats.meshlet_budget_fallback_draws++;
                                continue;
                            }
                            // Meshlet-only draw (no regular indexed VB/IB): select finest complete single LOD that fits
                            for (uint32_t li = 0u; li < mc.lod_count && li < CachedMeshletMesh::kMaxMeshletLods; ++li) {
                                const uint32_t lcnt = mc.lod_meshlet_counts[li];
                                if (lcnt > 0u && lcnt <= remaining && lcnt <= kMaxVisIdsPerDraw) {
                                    alloc_meshlets = lcnt;
                                    force_single_lod = true;
                                    forced_lod_level = li;
                                    break;
                                }
                            }
                            if (alloc_meshlets == 0u) {
                                meshlet_fallback_to_indexed[di] = 1u;
                                frame_gpu_driven_stats.meshlet_budget_fallback_draws++;
                                continue;
                            }
                        }

                        const size_t cslot_idx = compacted_meshlet_draws.size();
                        if (cslot_idx >= slot.meshlet_vis_ids_pool.size()) {
                            slot.meshlet_vis_ids_pool.push_back([device_ newBufferWithLength:kMaxVisIdsPerDraw * sizeof(uint32_t) options:MTLResourceStorageModePrivate]);
                            slot.meshlet_vis_args_pool.push_back([device_ newBufferWithLength:4u * sizeof(uint32_t) options:MTLResourceStorageModeShared]);
                        }
                        id<MTLBuffer> vids = slot.meshlet_vis_ids_pool[cslot_idx];
                        id<MTLBuffer> vargs = slot.meshlet_vis_args_pool[cslot_idx];
                        if (!vids || !vargs || (vids.length / sizeof(uint32_t)) < alloc_meshlets) {
                            meshlet_fallback_to_indexed[di] = 1u;
                            frame_gpu_driven_stats.meshlet_budget_fallback_draws++;
                            continue;
                        }

                        pass_meshlet_budget_used += alloc_meshlets;
                        uint32_t init_args[4] = {0u, 0u, 1u, 1u};
                        std::memcpy([vargs contents], init_args, sizeof(init_args));

                        CompactedMeshletDraw cmd{};
                        std::memcpy(cmd.mp.frustum_planes, frame_frustum, sizeof(frame_frustum));
                        cmd.mp.lod_params[0] = err_px_global;
                        cmd.mp.lod_params[1] = proj_y_scale;
                        cmd.mp.lod_params[2] = static_cast<float>(render_h_);
                        cmd.mp.lod_params[3] = max_s;
                        cmd.mp.object_bound[0] = world_c[0];
                        cmd.mp.object_bound[1] = world_c[1];
                        cmd.mp.object_bound[2] = world_c[2];
                        cmd.mp.object_bound[3] = mc.local_bound_radius * max_s;
                        cmd.mp.meshlet_count = mc.meshlet_count;
                        cmd.mp.hiz_enabled = hiz_temporal_valid ? 1u : 0u;
                        cmd.mp.hiz_mip_count = hiz_mip_count_;
                        // bit0 = normal-cone backface cull (opt-in via r.VioMeshlet.ConeCull because rasterizer is two-sided),
                        // bit1 = compacted indirect, bit2 = forced single complete LOD
                        bool enable_cone_cull = false;
                        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.ConeCull"))) {
                            enable_cone_cull = (cv->GetInt() != 0);
                        }
                        const bool single_sided = enable_cone_cull && (!item.masked && item.uniforms.material_flags[2] < 2.5f);
                        cmd.mp.cull_flags = 2u | (single_sided ? 1u : 0u) | (force_single_lod ? 4u : 0u);
                        cmd.mp.group_count = mc.group_count;
                        cmd.mp.max_visible_meshlets = alloc_meshlets;
                        cmd.mp.pad1 = forced_lod_level;
                        cmd.vis_ids_buf = vids;
                        cmd.vis_args_buf = vargs;
                        cmd.group_count = mc.group_count;
                        meshlet_compact_slot[di] = static_cast<int32_t>(cslot_idx);
                        compacted_meshlet_draws.push_back(cmd);
                    }
                    if (!compacted_meshlet_draws.empty()) {
                        id<MTLComputeCommandEncoder> mcenc = newComputeEncoder(cb);
                        [mcenc setComputePipelineState:meshlet_cull_compact_pso_];
                        [mcenc setBuffer:frame_cb offset:0 atIndex:2];
                        [mcenc setTexture:(hiz_tex_ ? hiz_tex_ : white_tex_) atIndex:0];
                        [mcenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                        for (size_t di = 0; di < draws.size(); ++di) {
                            int32_t sidx = meshlet_compact_slot[di];
                            if (sidx < 0) continue;
                            const auto& cmd = compacted_meshlet_draws[static_cast<size_t>(sidx)];
                            const Uuid7& ml_id = draws[di].meshlet_id.IsValid() ? draws[di].meshlet_id : draws[di].mesh_id;
                            const auto& mc = meshlet_cache_[ml_id];
                            [mcenc setBuffer:mc.meshlet_buf offset:0 atIndex:0];
                            [mcenc setBuffer:mc.group_buf offset:0 atIndex:1];
                            [mcenc setBytes:&draws[di].uniforms length:sizeof(GpuDrawUniforms) atIndex:3];
                            [mcenc setBytes:&cmd.mp length:sizeof(GpuMeshletDrawParamsGpu) atIndex:4];
                            [mcenc setBuffer:cmd.vis_ids_buf offset:0 atIndex:5];
                            [mcenc setBuffer:cmd.vis_args_buf offset:0 atIndex:6];
                            const NSUInteger mgroups = (mc.meshlet_count + 63u) / 64u;
                            [mcenc dispatchThreadgroups:MTLSizeMake(mgroups, 1, 1)
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                        [mcenc endEncoding];
                    }
                }

                auto encodeGeomSubpass = [&](id<MTLRenderCommandEncoder> enc, bool wantTrans,
                                             id<MTLTexture> sceneColTex, id<MTLTexture> sceneDepthTex) {
                    const bool use_trans_rt = wantTrans && rt_tlas_ready && pbr_translucent_rt_pso_ &&
                                              rt_instance_meta_buf_ && rt_instance_geom_buf_;
                    id<MTLRenderPipelineState> stdPSO = wantTrans
                        ? (use_trans_rt ? pbr_translucent_rt_pso_ : pbr_translucent_pso_)
                        : pbr_opaque_pso_;
                    id<MTLRenderPipelineState> instPSO = wantTrans
                        ? ((use_trans_rt && pbr_instanced_translucent_rt_pso_) ? pbr_instanced_translucent_rt_pso_ : pbr_instanced_translucent_pso_)
                        : pbr_instanced_opaque_pso_;
                    id<MTLRenderPipelineState> activePSO = stdPSO;
                    [enc setRenderPipelineState:activePSO];
                    [enc setDepthStencilState:wantTrans ? depth_readonly_ : depth_opaque_];
                    [enc setVertexBuffer:frame_cb offset:0 atIndex:1];
                    [enc setVertexBytes:&mpc_uniforms_ length:sizeof(mpc_uniforms_) atIndex:10];
                    [enc setFragmentBuffer:frame_cb offset:0 atIndex:0];
                    [enc setFragmentBuffer:active_clustered_lights_buf offset:0 atIndex:2];
                    [enc setFragmentBuffer:cluster_grid_buf_ offset:0 atIndex:3];
                    [enc setFragmentBuffer:cluster_indices_buf_ offset:0 atIndex:4];
                    [enc setFragmentBytes:cluster_info_u length:sizeof(cluster_info_u) atIndex:5];
                    [enc setFragmentBuffer:active_vsm_pt_buf offset:0 atIndex:6];
                    [enc setFragmentBytes:&vsm_u length:sizeof(vsm_u) atIndex:7];
                    [enc setFragmentBytes:&point_shadow_info_ length:sizeof(point_shadow_info_) atIndex:8];
                    [enc setFragmentBytes:&surface_cache_u_ length:sizeof(surface_cache_u_) atIndex:9];
                    [enc setFragmentBytes:&mpc_uniforms_ length:sizeof(mpc_uniforms_) atIndex:10];
                    if (use_trans_rt) {
                        uint32_t rt_trans_u[4] = {rt_instance_meta_count_, 1u, 0u, 0u};
                        // Buffer slots 13..16 stay strictly disjoint from custom_pbr_fs slots 11..12!
                        [enc setFragmentAccelerationStructure:rt_tlas_ atBufferIndex:13];
                        [enc setFragmentBuffer:rt_instance_meta_buf_ offset:0 atIndex:14];
                        [enc setFragmentBuffer:rt_instance_geom_buf_ offset:0 atIndex:15];
                        [enc setFragmentBytes:rt_trans_u length:sizeof(rt_trans_u) atIndex:16];
                        if (!rt_blas_res.empty()) {
                            [enc useResources:rt_blas_res.data() count:rt_blas_res.size()
                                        usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        }
                        if (!rt_bindless_resources_.empty()) {
                            [enc useResources:rt_bindless_resources_.data() count:rt_bindless_resources_.size()
                                        usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        } else if (white_tex_) {
                            [enc useResource:white_tex_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        }
                    }
                    [enc setFragmentTexture:shadow_depth_tex_ atIndex:1];
                    [enc setFragmentTexture:local_shadow_depth_tex_ atIndex:4];
                    [enc setFragmentTexture:sceneColTex atIndex:5];
                    [enc setFragmentTexture:sceneDepthTex atIndex:6];
                    [enc setFragmentTexture:active_vsm_atlas atIndex:7];
                    [enc setFragmentTexture:(sky_ibl_cubemap_ ? sky_ibl_cubemap_ : dummy_sky_cubemap_) atIndex:8];
                    [enc setFragmentTexture:(brdf_lut_tex_ ? brdf_lut_tex_ : white_tex_) atIndex:9];
                    for (NSUInteger s = 10; s <= 16; ++s) {
                        [enc setFragmentTexture:white_tex_ atIndex:s];
                    }
                    [enc setFragmentTexture:active_point_shadow atIndex:17];
                    [enc setFragmentTexture:(sc_active ? probe_sh_tex_[0] : dummy_probe_sh0_tex_) atIndex:18];
                    [enc setFragmentTexture:(sc_active ? probe_sh_tex_[1] : dummy_probe_sh_zero_tex_) atIndex:19];
                    [enc setFragmentTexture:(sc_active ? probe_sh_tex_[2] : dummy_probe_sh_zero_tex_) atIndex:20];
                    [enc setFragmentTexture:(sc_active ? probe_sh_tex_[3] : dummy_probe_sh_zero_tex_) atIndex:21];
                    // Texture slot 24 stays strictly disjoint from custom_pbr_fs RVT slots 22..23!
                    [enc setFragmentTexture:(sky_aerial_lut_tex_ ? sky_aerial_lut_tex_ : dummy_probe_sh_zero_tex_) atIndex:24];
                    [enc setFragmentSamplerState:linear_sampler_ atIndex:0];

                    // Execute GPU-Driven PSO-Bucketed Indirect Command Buffer batches for standard & custom opaque materials
                    if (!wantTrans && indirect_draw_count > 0u && !indirect_buckets.empty() && indirect_cmd_buf_) {
                        [enc setDepthStencilState:depth_opaque_];
                        [enc useResource:frame_cb usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
                        [enc useResource:slot.indirect_uniforms_buf usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
                        [enc useResource:slot.indirect_scene_args_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        [enc useResource:slot.indirect_tex_arg_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        [enc useResource:slot.indirect_tex_indices_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        if (slot.indirect_custom_params_buf) [enc useResource:slot.indirect_custom_params_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        if (slot.mpc_uniforms_buf) [enc useResource:slot.mpc_uniforms_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        if (active_clustered_lights_buf) [enc useResource:active_clustered_lights_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        if (cluster_grid_buf_) [enc useResource:cluster_grid_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        if (cluster_indices_buf_) [enc useResource:cluster_indices_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        if (active_vsm_pt_buf) [enc useResource:active_vsm_pt_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        if (!indirect_vs_resources.empty()) {
                            [enc useResources:indirect_vs_resources.data()
                                        count:indirect_vs_resources.size()
                                        usage:MTLResourceUsageRead
                                       stages:MTLRenderStageVertex];
                        }
                        if (!indirect_fs_resources.empty()) {
                            [enc useResources:indirect_fs_resources.data()
                                        count:indirect_fs_resources.size()
                                        usage:MTLResourceUsageRead
                                       stages:MTLRenderStageFragment];
                        }
                        for (const auto& b : indirect_buckets) {
                            if (!b.pso || b.count == 0u) continue;
                            [enc setRenderPipelineState:b.pso];
                            activePSO = b.pso;
                            [enc executeCommandsInBuffer:indirect_cmd_buf_ withRange:NSMakeRange(b.start, b.count)];
                        }
                        [enc setRenderPipelineState:stdPSO];
                        activePSO = stdPSO;
                        [enc setVertexBuffer:frame_cb offset:0 atIndex:1];
                        [enc setVertexBytes:&mpc_uniforms_ length:sizeof(mpc_uniforms_) atIndex:10];
                        [enc setFragmentBuffer:frame_cb offset:0 atIndex:0];
                        [enc setFragmentBuffer:active_clustered_lights_buf offset:0 atIndex:2];
                        [enc setFragmentBuffer:cluster_grid_buf_ offset:0 atIndex:3];
                        [enc setFragmentBuffer:cluster_indices_buf_ offset:0 atIndex:4];
                        [enc setFragmentBytes:cluster_info_u length:sizeof(cluster_info_u) atIndex:5];
                        [enc setFragmentBuffer:active_vsm_pt_buf offset:0 atIndex:6];
                        [enc setFragmentBytes:&vsm_u length:sizeof(vsm_u) atIndex:7];
                        [enc setFragmentBytes:&point_shadow_info_ length:sizeof(point_shadow_info_) atIndex:8];
                        [enc setFragmentBytes:&surface_cache_u_ length:sizeof(surface_cache_u_) atIndex:9];
                        [enc setFragmentBytes:&mpc_uniforms_ length:sizeof(mpc_uniforms_) atIndex:10];
                    }

                    for (size_t di = 0; di < draws.size(); ++di) {
                        const auto& item = draws[di];
                        if (item.shadow_only || item.translucent != wantTrans) continue;
                        if (!wantTrans && (handled_by_indirect[di] || handled_by_visbuf[di])) continue;

                        id<MTLTexture> tex = white_tex_;
                        id<MTLTexture> norm_tex = white_tex_;
                        id<MTLTexture> rough_tex = white_tex_;
                        GpuDrawUniforms u = item.uniforms;
                        if (item.texture_id.IsValid()) {
                            auto tit = texture_cache_.find(item.texture_id);
                            if (tit != texture_cache_.end() && tit->second) {
                                tex = tit->second;
                                u.material_params[3] = (srgb_textures_.count(item.texture_id) > 0u) ? 2.f : 1.f;
                            }
                        }
                        if (item.normal_texture_id.IsValid()) {
                            auto nit = texture_cache_.find(item.normal_texture_id);
                            if (nit != texture_cache_.end() && nit->second) {
                                norm_tex = nit->second;
                                u.material_flags[0] = 1.f;
                            }
                        }
                        if (item.roughness_texture_id.IsValid()) {
                            auto rit = texture_cache_.find(item.roughness_texture_id);
                            if (rit != texture_cache_.end() && rit->second) {
                                rough_tex = rit->second;
                                if (u.material_flags[1] < 0.5f) u.material_flags[1] = 1.f;
                            }
                        }
                        if (item.masked) {
                            u.extra_params[0] = std::max(item.opacity_mask_clip, 0.01f);
                        }

                        if (!wantTrans && item.use_meshlet_shader && meshlet_pbr_pso_ && !meshlet_fallback_to_indexed[di]) {
                            const Uuid7& ml_id = item.meshlet_id.IsValid() ? item.meshlet_id : item.mesh_id;
                            auto mit = meshlet_cache_.find(ml_id);
                            const int32_t cslot = meshlet_compact_slot[di];
                            const bool use_compact_indirect = (cslot >= 0 && static_cast<size_t>(cslot) < compacted_meshlet_draws.size());
                            const bool can_direct = (!use_compact_indirect && mit != meshlet_cache_.end() &&
                                                     mit->second.meshlet_count > 0u && mit->second.vbuf &&
                                                     mit->second.meshlet_count <= kMaxVisIdsPerDraw &&
                                                     pass_meshlet_budget_used + mit->second.meshlet_count <= max_meshlets_per_pass);
                            if (mit != meshlet_cache_.end() && mit->second.meshlet_count > 0 && mit->second.vbuf &&
                                (use_compact_indirect || can_direct)) {
                                if (@available(macOS 13.0, *)) {
                                    const auto& mc = mit->second;
                                    if (!use_compact_indirect) {
                                        pass_meshlet_budget_used += mc.meshlet_count;
                                        frame_gpu_driven_stats.meshlet_direct_draws++;
                                    }
                                    const bool mesh_needs_discard = item.masked || (u.extra_params[0] > 0.0f) ||
                                                                    (u.material_flags[2] > 3.5f) || (u.base_color[3] < 0.99f);
                                    id<MTLRenderPipelineState> wantMeshPSO = (mesh_needs_discard && meshlet_pbr_masked_pso_)
                                        ? meshlet_pbr_masked_pso_ : meshlet_pbr_pso_;
                                    bool meshCustom = false;
                                    if (item.custom_shader_id.IsValid()) {
                                        std::lock_guard<std::mutex> lk(custom_pso_mutex_);
                                        auto mcit = custom_meshlet_psos_.find(item.custom_shader_id);
                                        if (mcit != custom_meshlet_psos_.end() && mcit->second) {
                                            wantMeshPSO = mcit->second;
                                            meshCustom = true;
                                        }
                                    }
                                    if (activePSO != wantMeshPSO) {
                                        [enc setRenderPipelineState:wantMeshPSO];
                                        activePSO = wantMeshPSO;
                                    }
                                    if (meshCustom) {
                                        [enc setFragmentBytes:&item.custom_mat_params length:sizeof(GpuCustomMaterialParams) atIndex:11];
                                        [enc setFragmentBytes:&rvt_u_ length:sizeof(rvt_u_) atIndex:12];
                                        [enc setFragmentTexture:active_rvt_pt atIndex:22];
                                        [enc setFragmentTexture:active_rvt_atlas atIndex:23];
                                        if (item.custom_texture_ids[0].IsValid()) {
                                            auto c0 = texture_cache_.find(item.custom_texture_ids[0]);
                                            if (c0 != texture_cache_.end() && c0->second) {
                                                tex = c0->second;
                                                u.material_params[3] = (srgb_textures_.count(item.custom_texture_ids[0]) > 0u) ? 2.f : 1.f;
                                            }
                                        }
                                        for (uint32_t tslot = 1; tslot < RenderDrawItem::kMaxCustomMaterialTextures; ++tslot) {
                                            id<MTLTexture> ctex = white_tex_;
                                            if (item.custom_texture_ids[tslot].IsValid()) {
                                                auto ct = texture_cache_.find(item.custom_texture_ids[tslot]);
                                                if (ct != texture_cache_.end() && ct->second) ctex = ct->second;
                                            }
                                            [enc setFragmentTexture:ctex atIndex:static_cast<NSUInteger>(9u + tslot)];
                                        }
                                        frame_gpu_driven_stats.meshlet_custom_pso_draws++;
                                    }
                                    frame_gpu_driven_stats.meshlet_draws_submitted++;
                                    GpuMeshletDrawParamsGpu mp{};
                                    if (use_compact_indirect) {
                                        mp = compacted_meshlet_draws[static_cast<size_t>(cslot)].mp;
                                        frame_gpu_driven_stats.meshlet_groups_tested += std::max(1u, mc.group_count);
                                        frame_gpu_driven_stats.meshlet_indirect_dispatches++;
                                    } else {
                                        std::memcpy(mp.frustum_planes, frame_frustum, sizeof(frame_frustum));
                                        auto colLen = [&](int c) {
                                            float x = u.model.m[c * 4 + 0], y = u.model.m[c * 4 + 1], z = u.model.m[c * 4 + 2];
                                            return std::sqrt(x * x + y * y + z * z);
                                        };
                                        float max_s = std::max({colLen(0), colLen(1), colLen(2), 1e-4f});
                                        float err_px = 1.0f;
                                        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.ScreenErrorPx"))) {
                                            err_px = std::clamp(cv->GetFloat(), 0.25f, 16.0f);
                                        }
                                        mp.lod_params[0] = err_px;
                                        mp.lod_params[1] = proj_y_scale;
                                        mp.lod_params[2] = static_cast<float>(render_h_);
                                        mp.lod_params[3] = max_s;
                                        const float lcx = mc.local_bound_center[0];
                                        const float lcy = mc.local_bound_center[1];
                                        const float lcz = mc.local_bound_center[2];
                                        mp.object_bound[0] = u.model.m[0] * lcx + u.model.m[4] * lcy + u.model.m[8] * lcz + u.model.m[12];
                                        mp.object_bound[1] = u.model.m[1] * lcx + u.model.m[5] * lcy + u.model.m[9] * lcz + u.model.m[13];
                                        mp.object_bound[2] = u.model.m[2] * lcx + u.model.m[6] * lcy + u.model.m[10] * lcz + u.model.m[14];
                                        mp.object_bound[3] = mc.local_bound_radius * max_s;
                                        mp.meshlet_count = mc.meshlet_count;
                                        mp.hiz_enabled = hiz_temporal_valid ? 1u : 0u;
                                        mp.hiz_mip_count = hiz_mip_count_;
                                        bool enable_cone_cull = false;
                                        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.ConeCull"))) {
                                            enable_cone_cull = (cv->GetInt() != 0);
                                        }
                                        mp.cull_flags = (enable_cone_cull && !item.masked && item.uniforms.material_flags[2] < 2.5f) ? 1u : 0u;
                                        mp.group_count = mc.group_count;
                                        mp.max_visible_meshlets = mc.meshlet_count;
                                    }

                                    [enc setObjectBuffer:mc.meshlet_buf offset:0 atIndex:0];
                                    [enc setObjectBuffer:frame_cb offset:0 atIndex:1];
                                    [enc setObjectBytes:&u length:sizeof(u) atIndex:2];
                                    [enc setObjectBytes:&mp length:sizeof(mp) atIndex:3];
                                    if (use_compact_indirect) {
                                        const auto& cmd = compacted_meshlet_draws[static_cast<size_t>(cslot)];
                                        [enc setObjectBuffer:cmd.vis_ids_buf offset:0 atIndex:4];
                                        [enc setObjectBuffer:cmd.vis_args_buf offset:0 atIndex:5];
                                    } else {
                                        [enc setObjectBuffer:mc.meshlet_vert_buf offset:0 atIndex:4];
                                        [enc setObjectBuffer:mc.meshlet_vert_buf offset:0 atIndex:5];
                                    }
                                    [enc setObjectTexture:(hiz_tex_ ? hiz_tex_ : white_tex_) atIndex:0];
                                    [enc setObjectSamplerState:clamp_nearest_sampler_ atIndex:0];

                                    [enc setMeshBuffer:mc.vbuf offset:0 atIndex:0];
                                    [enc setMeshBuffer:mc.meshlet_buf offset:0 atIndex:1];
                                    [enc setMeshBuffer:mc.meshlet_vert_buf offset:0 atIndex:2];
                                    [enc setMeshBuffer:mc.meshlet_tri_buf offset:0 atIndex:3];
                                    [enc setMeshBuffer:frame_cb offset:0 atIndex:4];
                                    [enc setMeshBytes:&u length:sizeof(u) atIndex:5];

                                    [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
                                    [enc setFragmentBuffer:active_vsm_pt_buf offset:0 atIndex:6];
                                    [enc setFragmentBytes:&vsm_u length:sizeof(vsm_u) atIndex:7];
                                    [enc setFragmentTexture:tex atIndex:0];
                                    [enc setFragmentTexture:norm_tex atIndex:2];
                                    [enc setFragmentTexture:rough_tex atIndex:3];
                                    [enc setFragmentTexture:sceneColTex atIndex:5];
                                    [enc setFragmentTexture:sceneDepthTex atIndex:6];
                                    [enc setFragmentTexture:active_vsm_atlas atIndex:7];

                                    if (use_compact_indirect) {
                                        const auto& cmd = compacted_meshlet_draws[static_cast<size_t>(cslot)];
                                        [enc drawMeshThreadgroupsWithIndirectBuffer:cmd.vis_args_buf
                                                               indirectBufferOffset:sizeof(uint32_t)
                                                        threadsPerObjectThreadgroup:MTLSizeMake(32, 1, 1)
                                                          threadsPerMeshThreadgroup:MTLSizeMake(64, 1, 1)];
                                    } else {
                                        const NSUInteger obj_groups = (mc.meshlet_count + 31u) / 32u;
                                        [enc drawMeshThreadgroups:MTLSizeMake(obj_groups, 1, 1)
                                       threadsPerObjectThreadgroup:MTLSizeMake(32, 1, 1)
                                         threadsPerMeshThreadgroup:MTLSizeMake(64, 1, 1)];
                                    }
                                    continue;
                                }
                            } else if (mit != meshlet_cache_.end() && mit->second.meshlet_count > 0 && mit->second.vbuf) {
                                frame_gpu_driven_stats.meshlet_budget_fallback_draws++;
                            }
                        }

                        CachedMeshBuffers* mb = ResolveMesh(item);
                        if (!mb || !mb->vbuf || !mb->ibuf) continue;

                        bool isInst = (item.instance_models != nullptr && item.instance_count > 1 && slot.instance_ring_buf != nil);
                        bool usingCustomPso = false;
                        const bool draw_needs_discard = !wantTrans && (item.masked || (u.extra_params[0] > 0.0f) ||
                                                                       (u.material_flags[2] > 3.5f) || (u.base_color[3] < 0.99f));
                        id<MTLRenderPipelineState> wantPSO = isInst
                            ? (draw_needs_discard && pbr_instanced_masked_pso_ ? pbr_instanced_masked_pso_ : instPSO)
                            : (draw_needs_discard && pbr_masked_pso_ ? pbr_masked_pso_ : stdPSO);
                        if (!isInst && item.custom_shader_id.IsValid()) {
                            std::lock_guard<std::mutex> lk(custom_pso_mutex_);
                            auto cit = custom_material_psos_.find(item.custom_shader_id);
                            if (cit != custom_material_psos_.end() && cit->second) {
                                wantPSO = cit->second;
                                usingCustomPso = true;
                            }
                        }
                        if (wantPSO != activePSO) {
                            [enc setRenderPipelineState:wantPSO];
                            activePSO = wantPSO;
                            [enc setVertexBuffer:frame_cb offset:0 atIndex:1];
                        }

                        if (usingCustomPso) {
                            [enc setVertexBytes:&item.custom_mat_params length:sizeof(GpuCustomMaterialParams) atIndex:11];
                            [enc setFragmentBytes:&item.custom_mat_params length:sizeof(GpuCustomMaterialParams) atIndex:11];
                            [enc setFragmentBytes:&rvt_u_ length:sizeof(rvt_u_) atIndex:12];
                            [enc setFragmentTexture:active_rvt_pt atIndex:22];
                            [enc setFragmentTexture:active_rvt_atlas atIndex:23];
                            if (item.custom_texture_ids[0].IsValid()) {
                                auto c0 = texture_cache_.find(item.custom_texture_ids[0]);
                                if (c0 != texture_cache_.end() && c0->second) {
                                    tex = c0->second;
                                    u.material_params[3] = (srgb_textures_.count(item.custom_texture_ids[0]) > 0u) ? 2.f : 1.f;
                                }
                            }
                            for (uint32_t tslot = 1; tslot < RenderDrawItem::kMaxCustomMaterialTextures; ++tslot) {
                                id<MTLTexture> ctex = white_tex_;
                                if (item.custom_texture_ids[tslot].IsValid()) {
                                    auto ct = texture_cache_.find(item.custom_texture_ids[tslot]);
                                    if (ct != texture_cache_.end() && ct->second) ctex = ct->second;
                                }
                                [enc setFragmentTexture:ctex atIndex:static_cast<NSUInteger>(9u + tslot)];
                            }
                        }

                        uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= mb->icount)
                            ? item.index_count : mb->icount;
                        uint32_t fidx = (item.first_index + icount <= mb->icount) ? item.first_index : 0u;

                        [enc setVertexBuffer:mb->vbuf offset:0 atIndex:0];
                        [enc setVertexBytes:&u length:sizeof(u) atIndex:2];
                        [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
                        [enc setFragmentTexture:tex atIndex:0];
                        [enc setFragmentTexture:norm_tex atIndex:2];
                        [enc setFragmentTexture:rough_tex atIndex:3];

                        frame_gpu_driven_stats.direct_submitted++;
                        if (isInst) {
                            [enc setVertexBuffer:slot.instance_ring_buf
                                          offset:sizeof(GpuMat4) * draw_inst_offsets[di]
                                         atIndex:3];
                            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                            indexCount:icount
                                             indexType:(mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                           indexBuffer:mb->ibuf
                                     indexBufferOffset:static_cast<NSUInteger>(fidx) * (mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))
                                         instanceCount:item.instance_count];
                        } else {
                            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                            indexCount:icount
                                             indexType:(mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                           indexBuffer:mb->ibuf
                                     indexBufferOffset:static_cast<NSUInteger>(fidx) * (mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                        }
                    }
                };

                // Phase 4C: Synchronize graphics command buffer with async compute queue right before first consumer (Pass 2A)
                if (frame_async_wait_val > 0u && async_compute_event_ != nil) {
                    if (@available(macOS 10.14, *)) {
                        [cb encodeWaitForEvent:async_compute_event_ value:frame_async_wait_val];
                    }
                }

                // 2A: Opaque Pass (Sky + Opaque geometry)
                {
                    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                    rpd.colorAttachments[0].texture = hdr_color_tex_;
                    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.45, 0.65, 0.85, 1.0);
                    rpd.colorAttachments[1].texture = normal_rough_tex_;
                    rpd.colorAttachments[1].loadAction = MTLLoadActionClear;
                    rpd.colorAttachments[1].storeAction = MTLStoreActionStore;
                    rpd.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                    rpd.colorAttachments[2].texture = rt_recv_tex_;
                    rpd.colorAttachments[2].loadAction = MTLLoadActionClear;
                    rpd.colorAttachments[2].storeAction = MTLStoreActionStore;
                    rpd.colorAttachments[2].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                    rpd.colorAttachments[3].texture = sun_direct_tex_;
                    rpd.colorAttachments[3].loadAction = MTLLoadActionClear;
                    rpd.colorAttachments[3].storeAction = MTLStoreActionStore;
                    rpd.colorAttachments[3].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                    rpd.depthAttachment.texture = depth_tex_;
                    rpd.depthAttachment.loadAction = MTLLoadActionClear;
                    rpd.depthAttachment.storeAction = MTLStoreActionStore;
                    rpd.depthAttachment.clearDepth = 1.0;
                    attachRenderTimestamps(rpd);

                    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
                    [enc setRenderPipelineState:sky_pso_];
                    [enc setDepthStencilState:depth_none_];
                    [enc setFragmentBuffer:frame_cb offset:0 atIndex:0];
                    [enc setFragmentTexture:(sky_trans_lut_tex_ ? sky_trans_lut_tex_ : white_tex_) atIndex:0];
                    [enc setFragmentTexture:(sky_ms_lut_tex_ ? sky_ms_lut_tex_ : white_tex_) atIndex:1];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

                    encodeGeomSubpass(enc, false, white_tex_, dummy_vsm_atlas_tex_);
                    [enc endEncoding];
                }

                // 2A-VisBuf: GPU-Driven Visibility Buffer (1024-Slot Bindless + Cluster LOD + Compact Tile Worklist + HW ICB + 64-bit Atomic SW Rasterizer)
                if (!visbuf_draws_cpu.empty() && vb_total_meshlets > 0u) {
                    const uint32_t max_tasks = std::min<uint32_t>(vb_total_meshlets, kMaxVisBufTasks);
                    ensureSlotBuf(slot.visbuf_draws_buf, visbuf_draws_cpu.size() * sizeof(GpuVisBufDrawDescCpu));
                    std::memcpy([slot.visbuf_draws_buf contents], visbuf_draws_cpu.data(), visbuf_draws_cpu.size() * sizeof(GpuVisBufDrawDescCpu));
                    ensureSlotBuf(slot.visbuf_hw_tasks_buf, static_cast<size_t>(max_tasks) * sizeof(GpuVisBufTaskCpu), MTLResourceStorageModePrivate);
                    ensureSlotBuf(slot.visbuf_sw_tasks_buf, static_cast<size_t>(max_tasks) * sizeof(GpuVisBufTaskCpu), MTLResourceStorageModePrivate);
                    ensureSlotBuf(slot.visbuf_task_counters_buf, 8u * sizeof(uint32_t));
                    ensureSlotBuf(slot.visbuf_sw_dispatch_args_buf, 4u * sizeof(uint32_t));
                    ensureSlotBuf(slot.visbuf_shade_dispatch_args_buf, 4u * sizeof(uint32_t));
                    ensureSlotBuf(slot.visbuf_stats_buf, 8u * sizeof(uint32_t));
                    ensureSlotBuf(slot.visbuf_tex_arg_buf, kMaxVisBufTextures * sizeof(uint64_t));

                    const uint32_t zero8[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                    const uint32_t args_init[4] = {0u, 1u, 1u, 0u};
                    std::memcpy([slot.visbuf_task_counters_buf contents], zero8, sizeof(zero8));
                    std::memcpy([slot.visbuf_sw_dispatch_args_buf contents], args_init, sizeof(args_init));
                    std::memcpy([slot.visbuf_shade_dispatch_args_buf contents], args_init, sizeof(args_init));
                    std::memcpy([slot.visbuf_stats_buf contents], zero8, sizeof(zero8));

                    // Append any unseen meshlet meshes into persistent private VisBuf pools (0 copies in steady state!)
                    if (!pending_vb_appends.empty()) {
                        auto growPrivatePool = [&](__strong id<MTLBuffer>& pool, size_t need_bytes,
                                                   __strong id<MTLBlitCommandEncoder>& blit) {
                            if (pool && pool.length >= need_bytes) return;
                            size_t cap = std::max<size_t>(need_bytes, pool ? (pool.length * 2u) : 65536u);
                            id<MTLBuffer> next = [device_ newBufferWithLength:cap options:MTLResourceStorageModePrivate];
                            if (pool && next && pool.length > 0u) {
                                if (!blit) blit = [cb blitCommandEncoder];
                                [blit copyFromBuffer:pool sourceOffset:0 toBuffer:next destinationOffset:0 size:pool.length];
                            }
                            pool = next;
                        };
                        id<MTLBlitCommandEncoder> pblit = nil;
                        growPrivatePool(visbuf_pool_verts_buf_, static_cast<size_t>(visbuf_pool_verts_count_) * sizeof(GpuVertex), pblit);
                        growPrivatePool(visbuf_pool_meshlets_buf_, static_cast<size_t>(visbuf_pool_meshlets_count_) * sizeof(FVioMeshlet), pblit);
                        growPrivatePool(visbuf_pool_mverts_buf_, std::max<size_t>(1u, visbuf_pool_mverts_count_) * sizeof(uint32_t), pblit);
                        growPrivatePool(visbuf_pool_mtris_buf_, std::max<size_t>(1u, visbuf_pool_mtris_count_) * sizeof(uint8_t), pblit);
                        if (!pblit) pblit = [cb blitCommandEncoder];
                        for (const auto& app : pending_vb_appends) {
                            [pblit copyFromBuffer:app.mesh->vbuf sourceOffset:0 toBuffer:visbuf_pool_verts_buf_
                                destinationOffset:static_cast<NSUInteger>(app.alloc.vert_off) * sizeof(GpuVertex)
                                             size:static_cast<NSUInteger>(app.mesh->vert_count) * sizeof(GpuVertex)];
                            [pblit copyFromBuffer:app.mesh->meshlet_buf sourceOffset:0 toBuffer:visbuf_pool_meshlets_buf_
                                destinationOffset:static_cast<NSUInteger>(app.alloc.meshlet_off) * sizeof(FVioMeshlet)
                                             size:static_cast<NSUInteger>(app.mesh->meshlet_count) * sizeof(FVioMeshlet)];
                            if (app.mesh->meshlet_vert_count > 0u) {
                                [pblit copyFromBuffer:app.mesh->meshlet_vert_buf sourceOffset:0 toBuffer:visbuf_pool_mverts_buf_
                                    destinationOffset:static_cast<NSUInteger>(app.alloc.mvert_off) * sizeof(uint32_t)
                                                 size:static_cast<NSUInteger>(app.mesh->meshlet_vert_count) * sizeof(uint32_t)];
                            }
                            if (app.mesh->meshlet_tri_count > 0u) {
                                [pblit copyFromBuffer:app.mesh->meshlet_tri_buf sourceOffset:0 toBuffer:visbuf_pool_mtris_buf_
                                    destinationOffset:static_cast<NSUInteger>(app.alloc.mtri_off) * sizeof(uint8_t)
                                                 size:static_cast<NSUInteger>(app.mesh->meshlet_tri_count) * sizeof(uint8_t)];
                            }
                        }
                        [pblit endEncoding];
                    }

                    float vb_cluster_err_px = 1.0f;
                    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioVisBuf.ClusterErrorPx"))) {
                        vb_cluster_err_px = std::clamp(cv->GetFloat(), 0.0f, 32.0f);
                    }
                    GpuVisBufParamsCpu vp{};
                    std::memcpy(vp.frustum_planes, frame_frustum, sizeof(frame_frustum));
                    vp.width = static_cast<uint32_t>(render_w_);
                    vp.height = static_cast<uint32_t>(render_h_);
                    vp.total_meshlets = vb_total_meshlets;
                    vp.draw_count = static_cast<uint32_t>(visbuf_draws_cpu.size());
                    vp.cluster_light_count = clustered_light_count_;
                    vp.tiles_x = (vp.width + 15u) / 16u;
                    vp.tiles_y = (vp.height + 15u) / 16u;
                    const bool vb_aerial_active = (sky_aerial_lut_tex_ != nil && sky_aerial_lut_valid_);
                    vp.flags = (visbuf_tile_classify_enabled_ ? 1u : 0u) |
                               (visbuf_depth_resolve_enabled_ ? 2u : 0u) | 4u |
                               (vb_aerial_active ? 8u : 0u) |
                               (sc_active ? 16u : 0u);
                    vp.max_tasks = max_tasks;
                    vp.proj_scale = proj_y_scale;
                    vp.sw_px_threshold = 10.0f;
                    vp.rt_flags = cluster_info_u[3];
                    vp.cluster_error_px = vb_cluster_err_px;

                    const size_t tile_buf_bytes = std::max<size_t>(static_cast<size_t>(vp.tiles_x) * vp.tiles_y * sizeof(uint32_t), 256u);
                    if (!visbuf_tile_masks_buf_ || visbuf_tile_masks_buf_.length < tile_buf_bytes) {
                        visbuf_tile_masks_buf_ = [device_ newBufferWithLength:tile_buf_bytes options:MTLResourceStorageModePrivate];
                    }
                    if (!visbuf_active_tiles_buf_ || visbuf_active_tiles_buf_.length < tile_buf_bytes) {
                        visbuf_active_tiles_buf_ = [device_ newBufferWithLength:tile_buf_bytes options:MTLResourceStorageModePrivate];
                    }
                    if (@available(macOS 13.0, *)) {
                        uint64_t tex_ids[kMaxVisBufTextures];
                        const uint64_t white_id = white_tex_.gpuResourceID._impl;
                        for (size_t ti = 0; ti < kMaxVisBufTextures; ++ti) {
                            tex_ids[ti] = (ti < visbuf_tex_table.size() && visbuf_tex_table[ti])
                                ? visbuf_tex_table[ti].gpuResourceID._impl : white_id;
                        }
                        std::memcpy([slot.visbuf_tex_arg_buf contents], tex_ids, sizeof(tex_ids));
                    }

                    // 1. Reset HW VisBuf ICB
                    {
                        id<MTLBlitCommandEncoder> rblit = [cb blitCommandEncoder];
                        [rblit resetCommandsInBuffer:visbuf_hw_icb_ withRange:NSMakeRange(0, max_tasks)];
                        [rblit endEncoding];
                    }

                    // 2. GPU-Driven Meshlet Classification + HW ICB Encoding + SW Indirect Args + SW Vis64 & Resolved Depth Clear
                    {
                        id<MTLComputeCommandEncoder> ce = newComputeEncoder(cb);
                        [ce setComputePipelineState:visbuf_build_tasks_pso_];
                        [ce setBuffer:frame_cb offset:0 atIndex:0];
                        [ce setBytes:&vp length:sizeof(vp) atIndex:1];
                        [ce setBuffer:slot.visbuf_draws_buf offset:0 atIndex:2];
                        [ce setBuffer:visbuf_pool_meshlets_buf_ offset:0 atIndex:3];
                        [ce setBuffer:visbuf_pool_mverts_buf_ offset:0 atIndex:4];
                        [ce setBuffer:visbuf_pool_mtris_buf_ offset:0 atIndex:5];
                        [ce setBuffer:visbuf_pool_verts_buf_ offset:0 atIndex:6];
                        [ce setBuffer:slot.visbuf_hw_tasks_buf offset:0 atIndex:7];
                        [ce setBuffer:slot.visbuf_sw_tasks_buf offset:0 atIndex:8];
                        [ce setBuffer:slot.visbuf_task_counters_buf offset:0 atIndex:9];
                        [ce setBuffer:slot.visbuf_sw_dispatch_args_buf offset:0 atIndex:10];
                        [ce setBuffer:visbuf_hw_icb_arg_buf_ offset:0 atIndex:11];
                        [ce useResource:visbuf_hw_icb_ usage:MTLResourceUsageWrite];
                        [ce dispatchThreadgroups:MTLSizeMake((vb_total_meshlets + 63u) / 64u, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                        [ce setComputePipelineState:visbuf_clear_pso_];
                        [ce setBytes:&vp length:sizeof(vp) atIndex:0];
                        [ce setBuffer:visbuf_sw_vis64_buf_ offset:0 atIndex:1];
                        [ce setTexture:visbuf_resolved_depth_tex_ atIndex:0];
                        [ce dispatchThreadgroups:MTLSizeMake((vp.width + 15u) / 16u, (vp.height + 15u) / 16u, 1)
                           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        [ce endEncoding];
                    }

                    // 3. Hardware Visibility Buffer Pass via GPU-Encoded Indirect Command Buffer
                    {
                        MTLRenderPassDescriptor* vbpd = [MTLRenderPassDescriptor renderPassDescriptor];
                        vbpd.colorAttachments[0].texture = visbuf_hw_id_tex_;
                        vbpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                        vbpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                        vbpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                        vbpd.depthAttachment.texture = depth_tex_;
                        vbpd.depthAttachment.loadAction = MTLLoadActionLoad;
                        vbpd.depthAttachment.storeAction = MTLStoreActionStore;
                        attachRenderTimestamps(vbpd);

                        id<MTLRenderCommandEncoder> venc = [cb renderCommandEncoderWithDescriptor:vbpd];
                        [venc setRenderPipelineState:visbuf_hw_pso_];
                        [venc setDepthStencilState:depth_opaque_];
                        [venc useResource:visbuf_pool_verts_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                        [venc useResource:frame_cb usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                        [venc useResource:slot.visbuf_draws_buf usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                        [venc useResource:slot.visbuf_hw_tasks_buf usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                        [venc useResource:visbuf_pool_meshlets_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                        [venc useResource:visbuf_pool_mverts_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                        [venc useResource:visbuf_pool_mtris_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                        [venc executeCommandsInBuffer:visbuf_hw_icb_ withRange:NSMakeRange(0, max_tasks)];
                        if (transient_fence_) [venc updateFence:transient_fence_ afterStages:MTLRenderStageFragment];
                        [venc endEncoding];
                    }

                    // 4. Indirect 64-bit Atomic Compute SW Micro-Triangle Rasterizer + 5. Tile Classify + 6. Uber-Material Shade
                    {
                        id<MTLComputeCommandEncoder> ce = newComputeEncoder(cb);
                        if (transient_fence_) [ce waitForFence:transient_fence_];
                        [ce setComputePipelineState:visbuf_sw_raster_pso_];
                        [ce setBuffer:frame_cb offset:0 atIndex:0];
                        [ce setBytes:&vp length:sizeof(vp) atIndex:1];
                        [ce setBuffer:slot.visbuf_draws_buf offset:0 atIndex:2];
                        [ce setBuffer:slot.visbuf_sw_tasks_buf offset:0 atIndex:3];
                        [ce setBuffer:visbuf_pool_meshlets_buf_ offset:0 atIndex:4];
                        [ce setBuffer:visbuf_pool_mverts_buf_ offset:0 atIndex:5];
                        [ce setBuffer:visbuf_pool_mtris_buf_ offset:0 atIndex:6];
                        [ce setBuffer:visbuf_pool_verts_buf_ offset:0 atIndex:7];
                        [ce setBuffer:visbuf_sw_vis64_buf_ offset:0 atIndex:8];
                        [ce setBuffer:slot.visbuf_stats_buf offset:0 atIndex:9];
                        [ce setBuffer:slot.visbuf_task_counters_buf offset:0 atIndex:10];
                        [ce dispatchThreadgroupsWithIndirectBuffer:slot.visbuf_sw_dispatch_args_buf
                                              indirectBufferOffset:0
                                             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        const bool use_compact_tile_shade = (visbuf_tile_classify_enabled_ && visbuf_classify_pso_ &&
                                                             visbuf_tile_masks_buf_ && visbuf_active_tiles_buf_ &&
                                                             slot.visbuf_shade_dispatch_args_buf);
                        if (use_compact_tile_shade) {
                            [ce setComputePipelineState:visbuf_classify_pso_];
                            [ce setBytes:&vp length:sizeof(vp) atIndex:0];
                            [ce setBuffer:slot.visbuf_draws_buf offset:0 atIndex:1];
                            [ce setBuffer:visbuf_sw_vis64_buf_ offset:0 atIndex:2];
                            [ce setBuffer:slot.visbuf_hw_tasks_buf offset:0 atIndex:3];
                            [ce setBuffer:slot.visbuf_sw_tasks_buf offset:0 atIndex:4];
                            [ce setBuffer:visbuf_tile_masks_buf_ offset:0 atIndex:5];
                            [ce setBuffer:slot.visbuf_stats_buf offset:0 atIndex:6];
                            [ce setBuffer:visbuf_active_tiles_buf_ offset:0 atIndex:7];
                            [ce setBuffer:slot.visbuf_shade_dispatch_args_buf offset:0 atIndex:8];
                            [ce setTexture:visbuf_hw_id_tex_ atIndex:0];
                            [ce setTexture:depth_tex_ atIndex:1];
                            [ce dispatchThreadgroups:MTLSizeMake(vp.tiles_x, vp.tiles_y, 1)
                               threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        } else {
                            vp.flags &= ~1u;
                        }

                        [ce setComputePipelineState:visbuf_shade_pso_];
                        [ce setBuffer:frame_cb offset:0 atIndex:0];
                        [ce setBytes:&vp length:sizeof(vp) atIndex:1];
                        [ce setBuffer:slot.visbuf_draws_buf offset:0 atIndex:2];
                        [ce setBuffer:visbuf_pool_meshlets_buf_ offset:0 atIndex:3];
                        [ce setBuffer:visbuf_pool_mverts_buf_ offset:0 atIndex:4];
                        [ce setBuffer:visbuf_pool_mtris_buf_ offset:0 atIndex:5];
                        [ce setBuffer:visbuf_pool_verts_buf_ offset:0 atIndex:6];
                        [ce setBuffer:visbuf_sw_vis64_buf_ offset:0 atIndex:7];
                        [ce setBuffer:slot.visbuf_hw_tasks_buf offset:0 atIndex:8];
                        [ce setBuffer:slot.visbuf_sw_tasks_buf offset:0 atIndex:9];
                        [ce setBuffer:visbuf_tile_masks_buf_ offset:0 atIndex:10];
                        [ce setBuffer:slot.visbuf_stats_buf offset:0 atIndex:11];
                        [ce setBuffer:slot.visbuf_tex_arg_buf offset:0 atIndex:12];
                        [ce setBuffer:active_clustered_lights_buf offset:0 atIndex:13];
                        [ce setBuffer:cluster_grid_buf_ offset:0 atIndex:14];
                        [ce setBuffer:cluster_indices_buf_ offset:0 atIndex:15];
                        [ce setBuffer:active_vsm_pt_buf offset:0 atIndex:16];
                        [ce setBytes:&vsm_u length:sizeof(vsm_u) atIndex:17];
                        [ce setBytes:&point_shadow_info_ length:sizeof(point_shadow_info_) atIndex:18];
                        [ce setBytes:&surface_cache_u_ length:sizeof(surface_cache_u_) atIndex:19];
                        [ce setBuffer:visbuf_active_tiles_buf_ offset:0 atIndex:20];
                        {
                            std::vector<id<MTLResource>> vb_res;
                            vb_res.reserve(visbuf_tex_table.size());
                            for (id<MTLTexture> bt : visbuf_tex_table) {
                                if (bt) vb_res.push_back(bt);
                            }
                            if (!vb_res.empty()) {
                                [ce useResources:vb_res.data() count:vb_res.size() usage:MTLResourceUsageRead];
                            }
                        }
                        [ce setTexture:visbuf_hw_id_tex_ atIndex:0];
                        [ce setTexture:depth_tex_ atIndex:1];
                        [ce setTexture:hdr_color_tex_ atIndex:2];
                        [ce setTexture:normal_rough_tex_ atIndex:3];
                        [ce setTexture:visbuf_resolved_depth_tex_ atIndex:4];
                        [ce setTexture:shadow_depth_tex_ atIndex:5];
                        [ce setTexture:sky_ibl_cubemap_ atIndex:6];
                        [ce setTexture:brdf_lut_tex_ atIndex:7];
                        [ce setTexture:active_vsm_atlas atIndex:8];
                        [ce setTexture:local_shadow_depth_tex_ atIndex:9];
                        [ce setTexture:active_point_shadow atIndex:10];
                        [ce setTexture:(sc_active ? probe_sh_tex_[0] : dummy_probe_sh0_tex_) atIndex:11];
                        [ce setTexture:(sc_active ? probe_sh_tex_[1] : dummy_probe_sh_zero_tex_) atIndex:12];
                        [ce setTexture:(sc_active ? probe_sh_tex_[2] : dummy_probe_sh_zero_tex_) atIndex:13];
                        [ce setTexture:(sc_active ? probe_sh_tex_[3] : dummy_probe_sh_zero_tex_) atIndex:14];
                        [ce setTexture:rt_recv_tex_ atIndex:15];
                        [ce setTexture:sun_direct_tex_ atIndex:16];
                        [ce setTexture:(sky_aerial_lut_tex_ ? sky_aerial_lut_tex_ : dummy_probe_sh_zero_tex_) atIndex:17];
                        if (use_compact_tile_shade) {
                            [ce dispatchThreadgroupsWithIndirectBuffer:slot.visbuf_shade_dispatch_args_buf
                                                  indirectBufferOffset:0
                                                 threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        } else {
                            [ce dispatchThreadgroups:MTLSizeMake((vp.width + 15u) / 16u, (vp.height + 15u) / 16u, 1)
                               threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        }
                        if (transient_fence_) [ce updateFence:transient_fence_];
                        [ce endEncoding];
                    }

                    // 7. Merge SW VisBuf Depth back into depth_tex_ (depth_opaque_ LessEqual preserves Pass-2A depths!)
                    bool did_depth_resolve = false;
                    if (visbuf_depth_resolve_enabled_ && visbuf_depth_resolve_pso_ && depth_opaque_) {
                        MTLRenderPassDescriptor* dpd = [MTLRenderPassDescriptor renderPassDescriptor];
                        dpd.depthAttachment.texture = depth_tex_;
                        dpd.depthAttachment.loadAction = MTLLoadActionLoad;
                        dpd.depthAttachment.storeAction = MTLStoreActionStore;
                        attachRenderTimestamps(dpd);
                        id<MTLRenderCommandEncoder> denc = [cb renderCommandEncoderWithDescriptor:dpd];
                        if (transient_fence_) [denc waitForFence:transient_fence_ beforeStages:MTLRenderStageFragment];
                        [denc setRenderPipelineState:visbuf_depth_resolve_pso_];
                        [denc setDepthStencilState:depth_opaque_];
                        [denc setFragmentTexture:visbuf_resolved_depth_tex_ atIndex:0];
                        [denc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        if (transient_fence_) [denc updateFence:transient_fence_ afterStages:MTLRenderStageFragment];
                        [denc endEncoding];
                        did_depth_resolve = true;
                    }

                    frame_visbuf_stats.visbuf_passes = 1u;
                    frame_visbuf_stats.sw_depth_resolved = did_depth_resolve ? 1u : 0u;
                    frame_visbuf_stats.persistent_pool_meshes = static_cast<uint32_t>(visbuf_pool_map_.size());
                    frame_visbuf_stats.transient_allocs_last_frame = static_cast<uint32_t>(pending_vb_appends.size());
                    frame_visbuf_stats.sm66_bindless_active = true;
                    frame_visbuf_stats.gpu_indirect_tasks = true;
                    frame_vb_total_meshlets = vb_total_meshlets;
                    visbuf_ran = true;
                }
            markPass("HdrGeometryMRT", tp);

            // Issue #131: Track continuous visibility of drawn skinned instances for motion-history validation
            for (const auto& item : draws) {
                if (item.shadow_only) continue;
                if (CachedMeshBuffers* mb = ResolveMesh(item); mb && mb->is_skinned_inst) {
                    mb->last_drawn_frame = this_frame_seq;
                }
            }

            // Pass 2d: Per-Object Motion Vectors (RGBA16F: xy=vel, z=valid_mask) + Semantic Actor Pick ID (R32Uint)
            // Skip on large static scenes (>128 draws) when no dynamic motion & native res (preserves small-scene unit tests)
            tp = beginPassTiming();
            bool has_vel_draws = false;
            bool has_pick_draws = false;
            for (const auto& item : draws) {
                if (item.shadow_only || item.translucent) continue;
                if (item.has_prev_model || item.has_skinned_prev_pos) has_vel_draws = true;
                if (item.actor_pick_id != 0u) has_pick_draws = true;
                if (has_vel_draws && has_pick_draws) break;
            }
            const bool need_pick_pass = has_pick_draws && (draws.size() <= 128u || render_scale_ < 0.99f);
            const bool has_vel_or_pick_draws = has_vel_draws || need_pick_pass;
            ran_vel_pass = false;
            if (has_vel_or_pick_draws && object_vel_pick_pso_ && depth_tex_) {
                EnsureObjectVelTargets();
                if (object_vel_tex_ && actor_id_tex_) {
                    struct ObjectVelPickUniformsCpu {
                        GpuMat4  model;
                        GpuMat4  prev_model;
                        uint32_t id_flags[4];
                    };
                    MTLRenderPassDescriptor* vppd = [MTLRenderPassDescriptor renderPassDescriptor];
                    vppd.colorAttachments[0].texture = object_vel_tex_;
                    vppd.colorAttachments[0].loadAction = MTLLoadActionClear;
                    vppd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    vppd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                    vppd.colorAttachments[1].texture = actor_id_tex_;
                    vppd.colorAttachments[1].loadAction = MTLLoadActionClear;
                    vppd.colorAttachments[1].storeAction = MTLStoreActionStore;
                    vppd.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                    vppd.depthAttachment.texture = depth_tex_;
                    vppd.depthAttachment.loadAction = MTLLoadActionLoad;
                    vppd.depthAttachment.storeAction = MTLStoreActionDontCare;
                    attachRenderTimestamps(vppd);

                    id<MTLRenderCommandEncoder> vpenc = [cb renderCommandEncoderWithDescriptor:vppd];
                    id<MTLRenderPipelineState> curVPSO = nil;
                    [vpenc setDepthStencilState:depth_readonly_];
                    [vpenc setVertexBuffer:frame_cb offset:0 atIndex:1];
                    for (size_t di = 0; di < draws.size(); ++di) {
                        const auto& item = draws[di];
                        if (item.shadow_only || item.translucent) continue;
                        if (!item.has_prev_model && !item.has_skinned_prev_pos && (!need_pick_pass || item.actor_pick_id == 0u)) continue;
                        CachedMeshBuffers* mb = ResolveMesh(item);
                        if (!mb || !mb->vbuf || !mb->ibuf) continue;
                        const bool isInst = (item.instance_models != nullptr && item.instance_count > 1 &&
                                             slot.instance_ring_buf != nil && object_vel_pick_instanced_pso_ != nil);
                        id<MTLRenderPipelineState> wantVPSO = isInst ? object_vel_pick_instanced_pso_ : object_vel_pick_pso_;
                        if (wantVPSO != curVPSO) {
                            [vpenc setRenderPipelineState:wantVPSO];
                            curVPSO = wantVPSO;
                        }
                        uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= mb->icount)
                            ? item.index_count : mb->icount;
                        uint32_t fidx = (item.first_index + icount <= mb->icount) ? item.first_index : 0u;
                        ObjectVelPickUniformsCpu ovp{};
                        ovp.model = item.uniforms.model;
                        ovp.prev_model = item.has_prev_model ? item.prev_model : item.uniforms.model;
                        ovp.id_flags[0] = item.actor_pick_id;
                        const bool use_prev_skin = (mb->has_prev_pos && mb->prev_pos_buf != nil &&
                                                    mb->last_skinned_frame == this_frame_seq);
                        ovp.id_flags[1] = use_prev_skin ? 1u : 0u;
                        [vpenc setVertexBuffer:mb->vbuf offset:0 atIndex:0];
                        [vpenc setVertexBytes:&ovp length:sizeof(ovp) atIndex:2];
                        [vpenc setVertexBuffer:(use_prev_skin ? mb->prev_pos_buf : mb->vbuf) offset:0 atIndex:3];
                        if (isInst) {
                            [vpenc setVertexBuffer:slot.instance_ring_buf offset:sizeof(GpuMat4) * draw_inst_offsets[di] atIndex:4];
                            [vpenc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                              indexCount:icount
                                               indexType:(mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                             indexBuffer:mb->ibuf
                                       indexBufferOffset:static_cast<NSUInteger>(fidx) * (mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))
                                           instanceCount:item.instance_count];
                        } else {
                            [vpenc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                              indexCount:icount
                                               indexType:(mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                             indexBuffer:mb->ibuf
                                       indexBufferOffset:static_cast<NSUInteger>(fidx) * (mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                        }
                    }
                    [vpenc endEncoding];
                    ran_vel_pass = true;
                }
            }
            last_frame_ran_vel_pass_ = ran_vel_pass;
            markPass("ObjectVelocityAndPick", tp);

            // Pass 2c: VSM GPU Page Marking from Pass 2 Depth Buffer (half-res every frame into per-slot ring buffer)
            if (vsm_u.params[0] != 0u && vsm_mark_pso_ && slot.vsm_page_req_buf) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit fillBuffer:slot.vsm_page_req_buf range:NSMakeRange(0, slot.vsm_page_req_buf.length) value:0];
                [blit endEncoding];

                const uint32_t hw = (static_cast<uint32_t>(render_w_) + 1u) / 2u;
                const uint32_t hh = (static_cast<uint32_t>(render_h_) + 1u) / 2u;
                id<MTLComputeCommandEncoder> cenc = newComputeEncoder(cb);
                [cenc setComputePipelineState:vsm_mark_pso_];
                [cenc setBuffer:frame_cb offset:0 atIndex:0];
                [cenc setBytes:&vsm_u length:sizeof(vsm_u) atIndex:1];
                [cenc setBuffer:slot.vsm_page_req_buf offset:0 atIndex:2];
                [cenc setTexture:depth_tex_ atIndex:0];
                [cenc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((hw + 15u) / 16u),
                                                       static_cast<NSUInteger>((hh + 15u) / 16u), 1)
                     threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [cenc endEncoding];
                for (uint32_t lvl = 0u; lvl < FVioVirtualShadowMap::kClipmapLevels; ++lvl) {
                    const auto& cm = vsm_.GetClipmap(lvl);
                    slot.vsm_req_ox[lvl] = cm.page_origin_x;
                    slot.vsm_req_oy[lvl] = cm.page_origin_y;
                    slot.vsm_req_oz[lvl] = cm.page_origin_z;
                }
                slot.vsm_req_valid = true;
            }

            // Pass 2a: Hi-Z Depth Pyramid Build + Two-Phase Hi-Z Disocclusion Rescue + GPU RVT Feedback
            // Issue #61: Pre-created cached mip views, explicit texture barriers between mips, indirect Phase-2 & conditional Hi-Z refresh!
            tp = beginPassTiming();
            auto buildHiZPyramid = [&](bool conditional_refresh, id<MTLBuffer> refresh_args_buf) {
                if (!hiz_tex_ || !hiz_mip0_pso_ || !hiz_down_pso_ || hiz_mip_views_.empty()) return;
                id<MTLComputeCommandEncoder> cenc = newComputeEncoder(cb);
                [cenc setComputePipelineState:hiz_mip0_pso_];
                [cenc setTexture:depth_tex_ atIndex:0];
                [cenc setTexture:hiz_mip_views_[0] atIndex:1];
                if (conditional_refresh && refresh_args_buf) {
                    [cenc dispatchThreadgroupsWithIndirectBuffer:refresh_args_buf
                                            indirectBufferOffset:0
                                           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                } else {
                    [cenc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((render_w_ + 15) / 16),
                                                           static_cast<NSUInteger>((render_h_ + 15) / 16), 1)
                         threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                }
                [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                [cenc setComputePipelineState:hiz_down_pso_];
                NSUInteger mw = static_cast<NSUInteger>(render_w_);
                NSUInteger mh = static_cast<NSUInteger>(render_h_);
                for (uint32_t mip = 1u; mip < static_cast<uint32_t>(hiz_mip_views_.size()); ++mip) {
                    mw = std::max<NSUInteger>(1, mw >> 1);
                    mh = std::max<NSUInteger>(1, mh >> 1);
                    [cenc setTexture:hiz_mip_views_[mip - 1u] atIndex:0];
                    [cenc setTexture:hiz_mip_views_[mip] atIndex:1];
                    if (conditional_refresh && refresh_args_buf && mip < 16u) {
                        // Exact per-mip indirect args (0 threadgroups when rescued == 0, never over-dispatches!)
                        [cenc dispatchThreadgroupsWithIndirectBuffer:refresh_args_buf
                                                indirectBufferOffset:static_cast<NSUInteger>(mip) * 3u * sizeof(uint32_t)
                                               threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    } else if (!conditional_refresh) {
                        [cenc dispatchThreadgroups:MTLSizeMake((mw + 15u) / 16u, (mh + 15u) / 16u, 1)
                             threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    }
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];
                }
                [cenc endEncoding];
                hiz_valid_ = true;
            };
            buildHiZPyramid(false, nil);

            // Two-Phase Hi-Z Phase 2: indirect dispatch over only Phase-1 occluded draws + conditional 2nd Hi-Z refresh!
            if (indirect_draw_count > 0u && !indirect_buckets.empty() &&
                indirect_cmd_buf_phase2_ && indirect_encode_arg_buf_phase2_ &&
                indirect_encode_pbr_phase2_pso_ && slot.indirect_occluded_buf && slot.indirect_occluded_cnt_buf &&
                slot.phase2_dispatch_args_buf && slot.hiz_refresh_args_buf &&
                phase2_cull_u.hiz_enabled != 0u && hiz_tex_) {
                phase2_cull_u.hiz_enabled = 1u;
                id<MTLComputeCommandEncoder> p2c = newComputeEncoder(cb);
                [p2c setComputePipelineState:indirect_encode_pbr_phase2_pso_];
                [p2c setBuffer:slot.indirect_records_buf offset:0 atIndex:0];
                [p2c setBuffer:slot.indirect_mesh_refs_buf offset:0 atIndex:1];
                [p2c setBuffer:slot.indirect_uniforms_buf offset:0 atIndex:2];
                [p2c setBytes:&phase2_cull_u length:sizeof(phase2_cull_u) atIndex:3];
                [p2c setBuffer:frame_cb offset:0 atIndex:4];
                [p2c setBuffer:slot.indirect_scene_args_buf offset:0 atIndex:5];
                [p2c setBuffer:slot.indirect_counts_buf offset:0 atIndex:6];
                [p2c setBuffer:indirect_encode_arg_buf_phase2_ offset:0 atIndex:7];
                [p2c setBuffer:slot.indirect_occluded_buf offset:0 atIndex:8];
                [p2c setBuffer:slot.indirect_occluded_cnt_buf offset:0 atIndex:9];
                [p2c setBuffer:slot.hiz_refresh_args_buf offset:0 atIndex:10];
                [p2c setTexture:hiz_tex_ atIndex:0];
                [p2c setSamplerState:clamp_nearest_sampler_ atIndex:0];
                [p2c useResource:indirect_cmd_buf_phase2_ usage:MTLResourceUsageWrite];
                [p2c dispatchThreadgroupsWithIndirectBuffer:slot.phase2_dispatch_args_buf
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [p2c endEncoding];

                MTLRenderPassDescriptor* p2rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                p2rpd.colorAttachments[0].texture = hdr_color_tex_;
                p2rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                p2rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                p2rpd.colorAttachments[1].texture = normal_rough_tex_;
                p2rpd.colorAttachments[1].loadAction = MTLLoadActionLoad;
                p2rpd.colorAttachments[1].storeAction = MTLStoreActionStore;
                p2rpd.colorAttachments[2].texture = rt_recv_tex_;
                p2rpd.colorAttachments[2].loadAction = MTLLoadActionLoad;
                p2rpd.colorAttachments[2].storeAction = MTLStoreActionStore;
                p2rpd.colorAttachments[3].texture = sun_direct_tex_;
                p2rpd.colorAttachments[3].loadAction = MTLLoadActionLoad;
                p2rpd.colorAttachments[3].storeAction = MTLStoreActionStore;
                p2rpd.depthAttachment.texture = depth_tex_;
                p2rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                p2rpd.depthAttachment.storeAction = MTLStoreActionStore;
                attachRenderTimestamps(p2rpd);

                id<MTLRenderCommandEncoder> p2enc = [cb renderCommandEncoderWithDescriptor:p2rpd];
                [p2enc setDepthStencilState:depth_opaque_];
                [p2enc useResource:frame_cb usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
                [p2enc useResource:slot.indirect_uniforms_buf usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
                [p2enc useResource:slot.indirect_scene_args_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                [p2enc useResource:slot.indirect_tex_arg_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                [p2enc useResource:slot.indirect_tex_indices_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                if (slot.indirect_custom_params_buf) [p2enc useResource:slot.indirect_custom_params_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                if (slot.mpc_uniforms_buf) [p2enc useResource:slot.mpc_uniforms_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                if (active_clustered_lights_buf) [p2enc useResource:active_clustered_lights_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                if (cluster_grid_buf_) [p2enc useResource:cluster_grid_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                if (cluster_indices_buf_) [p2enc useResource:cluster_indices_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                if (active_vsm_pt_buf) [p2enc useResource:active_vsm_pt_buf usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                if (!indirect_vs_resources.empty()) {
                    [p2enc useResources:indirect_vs_resources.data() count:indirect_vs_resources.size() usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                }
                if (!indirect_fs_resources.empty()) {
                    [p2enc useResources:indirect_fs_resources.data() count:indirect_fs_resources.size() usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                }
                for (const auto& b : indirect_buckets) {
                    if (!b.pso || b.count == 0u) continue;
                    [p2enc setRenderPipelineState:b.pso];
                    [p2enc executeCommandsInBuffer:indirect_cmd_buf_phase2_ withRange:NSMakeRange(b.start, b.count)];
                }
                [p2enc endEncoding];

                // Conditional 2nd Hi-Z refresh (0 GPU work when rescued == 0!)
                buildHiZPyramid(true, slot.hiz_refresh_args_buf);
            }

            // Pass 2a-RVT: GPU Tile-Feedback Pass (writes visible virtual tile requests for RVT streaming)
            rvt_feedback_dispatched_ = false;
            if (rvt_u_.dims_enabled[3] != 0u && rvt_feedback_pso_ && rvt_feedback_buf_ && depth_tex_) {
                id<MTLBlitCommandEncoder> rblit = [cb blitCommandEncoder];
                [rblit fillBuffer:rvt_feedback_buf_ range:NSMakeRange(0, 256u * sizeof(uint32_t)) value:0];
                [rblit endEncoding];
                id<MTLComputeCommandEncoder> renc = newComputeEncoder(cb);
                [renc setComputePipelineState:rvt_feedback_pso_];
                [renc setBuffer:frame_cb offset:0 atIndex:0];
                [renc setBytes:&rvt_u_ length:sizeof(rvt_u_) atIndex:1];
                [renc setBuffer:rvt_feedback_buf_ offset:0 atIndex:2];
                [renc setTexture:depth_tex_ atIndex:0];
                NSUInteger gx = static_cast<NSUInteger>((render_w_ + 7) / 8);
                NSUInteger gy = static_cast<NSUInteger>((render_h_ + 7) / 8);
                [renc dispatchThreadgroups:MTLSizeMake(std::max<NSUInteger>(1, (gx + 7u) / 8u),
                                                       std::max<NSUInteger>(1, (gy + 7u) / 8u), 1)
                     threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [renc endEncoding];
                rvt_feedback_dispatched_ = true;
            }
            markPass("HiZPyramid", tp);

            // Pass 2b-RT: Hardware RT Soft Area Sun Shadows (2x1 Checkerboard + Blocker-Adaptive Denoise) &
            // ReSTIR DI (Unlimited Local Light RT Shadows) — runs immediately after Hi-Z compute and BEFORE
            // DeferredDecals + TranslucentGeometry so decals and clear glass SSR / water refraction see 100% sunlit HDR!
            if (enable_rt_soft_sun || enable_restir_di) {
                tp = beginPassTiming();
                EnsureRtTargets();
                if (enable_rt_soft_sun) EnsureRtSunShadowTargets();
                if (enable_restir_di)   EnsureRtRestirDiTargets();
                const bool run_soft_sun = enable_rt_soft_sun && rt_sun_shadow_raw_tex_ && rt_sun_shadow_hist_[0] && rt_sun_shadow_hist_[1] &&
                                          rt_prev_depth_tex_ && rt_prev_normal_tex_;
                const bool run_restir_di = enable_restir_di && rt_restir_di_res_[0] && rt_restir_di_res_[1] &&
                                           rt_restir_di_raw_tex_ && rt_restir_di_hist_[0] && rt_restir_di_hist_[1] &&
                                           rt_prev_depth_tex_ && rt_prev_normal_tex_;
                if (run_soft_sun || run_restir_di) {
                    const uint32_t rt_dir_frame = frame_rt_seq;
                    const bool temporal_on = !camera_cut;
                    const MTLSize rtTg = MTLSizeMake(8, 8, 1);
                    const MTLSize fullGroups = MTLSizeMake((hdr_color_tex_.width + 7u) / 8u, (hdr_color_tex_.height + 7u) / 8u, 1);
                    id<MTLComputeCommandEncoder> cenc = newComputeEncoder(cb);
                    if (!rt_blas_res.empty()) {
                        [cenc useResources:rt_blas_res.data() count:rt_blas_res.size() usage:MTLResourceUsageRead];
                    }
                    if (!rt_bindless_resources_.empty()) {
                        [cenc useResources:rt_bindless_resources_.data() count:rt_bindless_resources_.size() usage:MTLResourceUsageRead];
                    } else if (white_tex_) {
                        [cenc useResource:white_tex_ usage:MTLResourceUsageRead];
                    }

                    id<MTLTexture> resolved_sun_shadow_tex = white_tex_;
                    if (run_soft_sun) {
                        uint32_t tan_bits = 0u;
                        std::memcpy(&tan_bits, &rt_sun_tan_half_angle_, sizeof(uint32_t));
                        uint32_t sh_flags = (rt_tlas_has_masked_ ? 1u : 0u) |
                                            ((vsm_u.params[0] != 0u) ? 2u : 0u) |
                                            (((vsm_u.params[3] & 1u) != 0u) ? 4u : 0u) |
                                            (temporal_on ? 8u : 0u);
                        uint32_t sh_u[4] = {rt_dir_frame, tan_bits, sh_flags, rt_instance_meta_count_};
                        [cenc setComputePipelineState:rt_soft_sun_shadow_pso_];
                        [cenc setBuffer:frame_cb offset:0 atIndex:0];
                        [cenc setAccelerationStructure:rt_tlas_ atBufferIndex:1];
                        [cenc setBytes:sh_u length:sizeof(sh_u) atIndex:2];
                        [cenc setBuffer:active_vsm_pt_buf offset:0 atIndex:3];
                        [cenc setBytes:&vsm_u length:sizeof(vsm_u) atIndex:4];
                        [cenc setBuffer:rt_instance_geom_buf_ offset:0 atIndex:5];
                        [cenc setTexture:depth_tex_ atIndex:0];
                        [cenc setTexture:normal_rough_tex_ atIndex:1];
                        [cenc setTexture:sun_direct_tex_ atIndex:2];
                        [cenc setTexture:shadow_depth_tex_ atIndex:3];
                        [cenc setTexture:((vsm_u.params[0] != 0u && vsm_atlas_tex_) ? vsm_atlas_tex_ : dummy_vsm_atlas_tex_) atIndex:4];
                        [cenc setTexture:rt_sun_shadow_raw_tex_ atIndex:5];
                        [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                        [cenc dispatchThreadgroups:fullGroups threadsPerThreadgroup:rtTg];
                        [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                        const uint32_t ss_read = rt_sun_shadow_idx_;
                        const uint32_t ss_write = 1u - ss_read;
                        uint32_t dn_u[4] = {(rt_sun_shadow_initialized_ && temporal_on) ? 0u : 1u, tan_bits, rt_dir_frame, temporal_on ? 1u : 0u};
                        [cenc setComputePipelineState:rt_soft_sun_shadow_denoise_pso_];
                        [cenc setBuffer:frame_cb offset:0 atIndex:0];
                        [cenc setBytes:dn_u length:sizeof(dn_u) atIndex:1];
                        [cenc setTexture:rt_sun_shadow_raw_tex_ atIndex:0];
                        [cenc setTexture:rt_sun_shadow_hist_[ss_read] atIndex:1];
                        [cenc setTexture:depth_tex_ atIndex:2];
                        [cenc setTexture:normal_rough_tex_ atIndex:3];
                        [cenc setTexture:rt_prev_depth_tex_ atIndex:4];
                        [cenc setTexture:rt_prev_normal_tex_ atIndex:5];
                        [cenc setTexture:sun_direct_tex_ atIndex:6];
                        [cenc setTexture:rt_sun_shadow_hist_[ss_write] atIndex:7];
                        [cenc setSamplerState:clamp_linear_sampler_ atIndex:0];
                        [cenc setSamplerState:clamp_nearest_sampler_ atIndex:1];
                        [cenc dispatchThreadgroups:fullGroups threadsPerThreadgroup:rtTg];
                        rt_sun_shadow_idx_ = ss_write;
                        rt_sun_shadow_initialized_ = true;
                        resolved_sun_shadow_tex = rt_sun_shadow_hist_[ss_write];
                    } else {
                        rt_sun_shadow_initialized_ = false;
                    }

                    id<MTLTexture> resolved_restir_di_tex = white_tex_;
                    if (run_restir_di) {
                        const MTLSize diResGroups = MTLSizeMake((rt_restir_di_res_[0].width + 7u) / 8u,
                                                                (rt_restir_di_res_[0].height + 7u) / 8u, 1);
                        const MTLSize diShadeGroups = MTLSizeMake((rt_restir_di_hist_[0].width + 7u) / 8u,
                                                                  (rt_restir_di_hist_[0].height + 7u) / 8u, 1);
                        const uint32_t di_read = rt_restir_di_idx_;
                        const uint32_t di_write = 1u - di_read;
                        const uint32_t di_reset = (rt_restir_di_initialized_ && temporal_on) ? 0u : 1u;
                        const uint32_t di_geom_pack = (rt_tlas_has_masked_ ? 0x80000000u : 0u) |
                                                      (rt_instance_meta_count_ & 0x7FFFFFFFu);
                        uint32_t di_tu[4] = {rt_dir_frame, active_restir_light_count, di_reset, di_geom_pack};
                        [cenc setComputePipelineState:rt_restir_di_temporal_pso_];
                        [cenc setBuffer:frame_cb offset:0 atIndex:0];
                        [cenc setAccelerationStructure:rt_tlas_ atBufferIndex:1];
                        [cenc setBytes:di_tu length:sizeof(di_tu) atIndex:2];
                        [cenc setBuffer:restir_lights_buf_ offset:0 atIndex:3];
                        [cenc setBuffer:rt_instance_geom_buf_ offset:0 atIndex:4];
                        [cenc setTexture:depth_tex_ atIndex:0];
                        [cenc setTexture:normal_rough_tex_ atIndex:1];
                        [cenc setTexture:rt_recv_tex_ atIndex:2];
                        [cenc setTexture:rt_prev_depth_tex_ atIndex:3];
                        [cenc setTexture:rt_prev_normal_tex_ atIndex:4];
                        [cenc setTexture:rt_restir_di_res_[di_read] atIndex:5];
                        [cenc setTexture:rt_restir_di_res_[di_write] atIndex:6];
                        [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                        [cenc dispatchThreadgroups:diResGroups threadsPerThreadgroup:rtTg];
                        [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                        uint32_t di_su[4] = {rt_dir_frame, active_restir_light_count, 5u, di_geom_pack};
                        [cenc setComputePipelineState:rt_restir_di_spatial_shade_pso_];
                        [cenc setBuffer:frame_cb offset:0 atIndex:0];
                        [cenc setAccelerationStructure:rt_tlas_ atBufferIndex:1];
                        [cenc setBytes:di_su length:sizeof(di_su) atIndex:2];
                        [cenc setBuffer:restir_lights_buf_ offset:0 atIndex:3];
                        [cenc setBuffer:rt_instance_geom_buf_ offset:0 atIndex:4];
                        [cenc setTexture:rt_restir_di_res_[di_write] atIndex:0];
                        [cenc setTexture:depth_tex_ atIndex:1];
                        [cenc setTexture:normal_rough_tex_ atIndex:2];
                        [cenc setTexture:rt_recv_tex_ atIndex:3];
                        [cenc setTexture:rt_restir_di_raw_tex_ atIndex:4];
                        [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                        [cenc dispatchThreadgroups:diResGroups threadsPerThreadgroup:rtTg];
                        [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                        uint32_t di_du[4] = {di_reset, active_restir_light_count, rt_dir_frame, 0u};
                        [cenc setComputePipelineState:rt_restir_di_denoise_pso_];
                        [cenc setBuffer:frame_cb offset:0 atIndex:0];
                        [cenc setBytes:di_du length:sizeof(di_du) atIndex:1];
                        [cenc setBuffer:restir_lights_buf_ offset:0 atIndex:2];
                        [cenc setTexture:rt_restir_di_raw_tex_ atIndex:0];
                        [cenc setTexture:rt_restir_di_hist_[di_read] atIndex:1];
                        [cenc setTexture:depth_tex_ atIndex:2];
                        [cenc setTexture:normal_rough_tex_ atIndex:3];
                        [cenc setTexture:rt_prev_depth_tex_ atIndex:4];
                        [cenc setTexture:rt_prev_normal_tex_ atIndex:5];
                        [cenc setTexture:rt_restir_di_hist_[di_write] atIndex:6];
                        [cenc setTexture:rt_recv_tex_ atIndex:7];
                        [cenc setSamplerState:clamp_linear_sampler_ atIndex:0];
                        [cenc setSamplerState:clamp_nearest_sampler_ atIndex:1];
                        [cenc dispatchThreadgroups:diShadeGroups threadsPerThreadgroup:rtTg];

                        rt_restir_di_idx_ = di_write;
                        rt_restir_di_initialized_ = true;
                        resolved_restir_di_tex = rt_restir_di_hist_[di_write];
                    } else {
                        rt_restir_di_initialized_ = false;
                    }

                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];
                    uint32_t res_u[4] = {run_soft_sun ? 1u : 0u, run_restir_di ? 1u : 0u, 0u, 0u};
                    [cenc setComputePipelineState:rt_direct_resolve_pso_];
                    [cenc setBuffer:frame_cb offset:0 atIndex:0];
                    [cenc setBytes:res_u length:sizeof(res_u) atIndex:1];
                    [cenc setTexture:hdr_color_tex_ atIndex:0];
                    [cenc setTexture:sun_direct_tex_ atIndex:1];
                    [cenc setTexture:resolved_sun_shadow_tex atIndex:2];
                    [cenc setTexture:resolved_restir_di_tex atIndex:3];
                    [cenc setTexture:depth_tex_ atIndex:4];
                    [cenc setTexture:normal_rough_tex_ atIndex:5];
                    [cenc setTexture:rt_recv_tex_ atIndex:6];
                    [cenc setSamplerState:clamp_linear_sampler_ atIndex:0];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:1];
                    [cenc dispatchThreadgroups:fullGroups threadsPerThreadgroup:rtTg];
                    [cenc endEncoding];
                } else {
                    rt_sun_shadow_initialized_ = false;
                    rt_restir_di_initialized_ = false;
                }
                markPass("RT_DirectShadows_ReSTIR_DI", tp);
            } else {
                rt_sun_shadow_initialized_ = false;
                rt_restir_di_initialized_ = false;
            }

            // Pass 2b: Deferred Decals
            tp = beginPassTiming();
            if (!decals.empty() && decal_cube_buf_ && decal_pso_) {
                MTLRenderPassDescriptor* dpd = [MTLRenderPassDescriptor renderPassDescriptor];
                dpd.colorAttachments[0].texture = hdr_color_tex_;
                dpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                dpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                attachRenderTimestamps(dpd);
                id<MTLRenderCommandEncoder> denc = [cb renderCommandEncoderWithDescriptor:dpd];
                [denc setRenderPipelineState:decal_pso_];
                [denc setVertexBuffer:decal_cube_buf_ offset:0 atIndex:0];
                [denc setVertexBuffer:frame_cb offset:0 atIndex:1];
                [denc setFragmentBuffer:frame_cb offset:0 atIndex:0];
                [denc setFragmentTexture:depth_tex_ atIndex:0];
                [denc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                for (const auto& dec : decals) {
                    id<MTLTexture> dtex = white_tex_;
                    GpuDecalUniforms du = dec.uniforms;
                    if (dec.texture_id.IsValid()) {
                        auto tit = texture_cache_.find(dec.texture_id);
                        if (tit != texture_cache_.end() && tit->second) {
                            dtex = tit->second;
                            du.params[2] = 1.f;
                        }
                    }
                    [denc setVertexBytes:&dec.model length:sizeof(dec.model) atIndex:2];
                    [denc setFragmentBytes:&du length:sizeof(du) atIndex:1];
                    [denc setFragmentTexture:dtex atIndex:1];
                    [denc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:36];
                }
                [denc endEncoding];
            }
            markPass("DeferredDecals", tp);

            // Pass 2c-Trans: Translucent Geometry (glass/water refraction sees resolved RT soft shadows, ReSTIR DI & decals!)
            if (has_translucent) {
                tp = beginPassTiming();
                EnsureTranslucentCopyTargets();
                if (scene_color_copy_tex_ && scene_depth_copy_tex_) {
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    MTLSize fullSz = MTLSizeMake(static_cast<NSUInteger>(render_w_), static_cast<NSUInteger>(render_h_), 1);
                    [blit copyFromTexture:hdr_color_tex_
                              sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:fullSz
                                toTexture:scene_color_copy_tex_
                         destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                    [blit copyFromTexture:depth_tex_
                              sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:fullSz
                                toTexture:scene_depth_copy_tex_
                         destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                    [blit endEncoding];
                }

                MTLRenderPassDescriptor* trpd = [MTLRenderPassDescriptor renderPassDescriptor];
                trpd.colorAttachments[0].texture = hdr_color_tex_;
                trpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                trpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                trpd.colorAttachments[1].texture = normal_rough_tex_;
                trpd.colorAttachments[1].loadAction = MTLLoadActionLoad;
                trpd.colorAttachments[1].storeAction = MTLStoreActionStore;
                trpd.colorAttachments[2].texture = rt_recv_tex_;
                trpd.colorAttachments[2].loadAction = MTLLoadActionLoad;
                trpd.colorAttachments[2].storeAction = MTLStoreActionStore;
                trpd.colorAttachments[3].texture = sun_direct_tex_;
                trpd.colorAttachments[3].loadAction = MTLLoadActionLoad;
                trpd.colorAttachments[3].storeAction = MTLStoreActionStore;
                trpd.depthAttachment.texture = depth_tex_;
                trpd.depthAttachment.loadAction = MTLLoadActionLoad;
                trpd.depthAttachment.storeAction = MTLStoreActionStore;
                attachRenderTimestamps(trpd);

                id<MTLRenderCommandEncoder> tenc = [cb renderCommandEncoderWithDescriptor:trpd];
                encodeGeomSubpass(tenc, true,
                                  scene_color_copy_tex_ ? scene_color_copy_tex_ : white_tex_,
                                  scene_depth_copy_tex_ ? scene_depth_copy_tex_ : dummy_vsm_atlas_tex_);
                [tenc endEncoding];
                markPass("TranslucentGeometry", tp);
            }
            } // end Pass 2 geometry scope

            // Pass 3: Half-Res GTAO + Depth-Aware Bilateral Blur (Issue #72: waitForFence if aliased VisBuf ran)
            bool transient_fence_waited = false;
            tp = beginPassTiming();
            if (enable_gtao && gtao_tex_ && gtao_blur_tex_) {
                MTLRenderPassDescriptor* gpd = [MTLRenderPassDescriptor renderPassDescriptor];
                gpd.colorAttachments[0].texture = gtao_tex_;
                gpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                gpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                attachRenderTimestamps(gpd);
                id<MTLRenderCommandEncoder> genc = [cb renderCommandEncoderWithDescriptor:gpd];
                if (visbuf_ran && transient_fence_) {
                    [genc waitForFence:transient_fence_ beforeStages:MTLRenderStageFragment];
                    transient_fence_waited = true;
                }
                [genc setRenderPipelineState:gtao_pso_];
                [genc setFragmentBuffer:frame_cb offset:0 atIndex:0];
                [genc setFragmentTexture:depth_tex_ atIndex:0];
                [genc setFragmentTexture:normal_rough_tex_ atIndex:1];
                [genc setFragmentSamplerState:clamp_nearest_sampler_ atIndex:0];
                [genc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                if (transient_fence_) [genc updateFence:transient_fence_ afterStages:MTLRenderStageFragment];
                [genc endEncoding];

                MTLRenderPassDescriptor* bpd = [MTLRenderPassDescriptor renderPassDescriptor];
                bpd.colorAttachments[0].texture = gtao_blur_tex_;
                bpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                bpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                attachRenderTimestamps(bpd);
                id<MTLRenderCommandEncoder> benc = [cb renderCommandEncoderWithDescriptor:bpd];
                if (transient_fence_) [benc waitForFence:transient_fence_ beforeStages:MTLRenderStageFragment];
                [benc setRenderPipelineState:gtao_blur_pso_];
                [benc setFragmentTexture:gtao_tex_ atIndex:0];
                [benc setFragmentTexture:depth_tex_ atIndex:1];
                [benc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                [benc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                if (transient_fence_) [benc updateFence:transient_fence_ afterStages:MTLRenderStageFragment];
                [benc endEncoding];
            }
            markPass("GTAO_Bilateral", tp);

            // Pass 3b: Decoupled Metal 3 Hardware Ray Tracing (with Issue #123 diagnostic kernel parity)
            //   - Normal hot path: 1/4-res Diffuse RTGI + ReSTIR + 2-Pass 3x3 SVGF + 1/div-res Sharp Glossy Refl & 2-Ray Sky/Cavity AO
            //   - Diagnostic mode (SetRayTracingDiagnosticsEnabled(true)): exact per-purpose query-counting kernels at 1/div-res
            tp = beginPassTiming();
            const bool want_rt = ((aaa_flags & 64u) != 0u) && (rt_tlas_ != nil) && (rt_trace_pso_ != nil);
            if (want_rt) {
                EnsureRtTargets();
            }
            const bool enable_rt = want_rt && (rt_out_tex_ != nil) && (rt_refl_ao_raw_tex_ != nil);
            last_rt_pass_enabled_ = enable_rt;
            const uint32_t eff_max_refl_bounces = rt_dispatch_limits_explicit_
                ? std::min(rt_dispatch_limits_.max_reflection_bounces, 2u)
                : (((aaa_flags & 512u) != 0u) ? 2u : 1u);
            const uint32_t eff_gi_cands = rt_dispatch_limits_explicit_
                ? std::min(rt_dispatch_limits_.gi_candidates_per_sample, 2u)
                : (((aaa_flags & 512u) != 0u) ? (((aaa_flags & 8192u) != 0u) ? 2u : 1u) : 0u);
            const bool want_rt_multi_kernel = ((aaa_flags & 512u) != 0u) ||
                                              (rt_dispatch_limits_explicit_ && (eff_max_refl_bounces >= 2u || eff_gi_cands > 0u));
            const bool use_rt_diag = rt_diag_enabled_ && EnsureRtDiagPipelines();
            bool frame_rt_diag_ran = false;
            id<MTLBuffer> frame_rt_diag_buf = nil;
            const bool enable_rt_multibounce = enable_rt && want_rt_multi_kernel &&
                                               ((use_rt_diag ? rt_multi_bounce_pso_ : rt_diffuse_gi_pso_) != nil) &&
                                               (rt_restir_init_rad_ != nil) && (rt_restir_init_meta_ != nil);
            const bool use_decoupled_rt = enable_rt && !use_rt_diag && (rt_refl_ao_pso_ != nil) &&
                                          (rt_refl_ao_denoise_pso_ != nil) && rt_refl_ao_raw_tex_ &&
                                          rt_refl_ao_hist_[0] && rt_refl_ao_hist_[1] &&
                                          rt_prev_depth_tex_ && rt_prev_normal_tex_;
            last_rt_internal_w_ = enable_rt ? static_cast<uint32_t>(use_decoupled_rt ? rt_refl_ao_raw_tex_.width : rt_out_tex_.width) : 0u;
            last_rt_internal_h_ = enable_rt ? static_cast<uint32_t>(use_decoupled_rt ? rt_refl_ao_raw_tex_.height : rt_out_tex_.height) : 0u;
            const bool enable_rt_restir = enable_rt_multibounce && ((aaa_flags & 8192u) != 0u) && (eff_gi_cands > 0u) &&
                                          (rt_restir_temporal_pso_ != nil) && (rt_restir_spatial_pso_ != nil) &&
                                          rt_restir_rad_[0] && rt_restir_rad_[1] && rt_restir_meta_[0] && rt_restir_meta_[1] &&
                                          rt_prev_depth_tex_ && rt_prev_normal_tex_;
            const bool enable_rt_low_gi_preserve = use_decoupled_rt && (eff_gi_cands == 0u) &&
                                                   ((aaa_flags & kRhiAaaFlagRtDiffuseFillPreserve) != 0u) &&
                                                   (rt_out_tex_ != nil);
            const bool has_decoupled_diffuse_gi = (enable_rt_multibounce && eff_gi_cands > 0u) || enable_rt_low_gi_preserve;
            const bool enable_rt_denoise = (use_decoupled_rt ? has_decoupled_diffuse_gi : enable_rt) &&
                                           ((aaa_flags & 1024u) != 0u) &&
                                           (rt_svgf_temporal_pso_ != nil) && (rt_svgf_atrous_pso_ != nil) && (rt_copy_gbuf_pso_ != nil) &&
                                           rt_hist_tex_[0] && rt_hist_tex_[1] && rt_moments_tex_[0] && rt_moments_tex_[1] &&
                                           rt_denoise_tex_[0] && rt_denoise_tex_[1] && rt_prev_depth_tex_ && rt_prev_normal_tex_;
            id<MTLTexture> final_rt_tex = rt_out_tex_;
            id<MTLTexture> final_rt_refl_ao_tex = white_tex_;
            if (enable_rt) {
                if (use_rt_diag) {
                    if (!slot.rt_diag_counts_buf) {
                        slot.rt_diag_counts_buf = [device_ newBufferWithLength:sizeof(uint32_t) * 8u
                                                                       options:MTLResourceStorageModeShared];
                    }
                    if (slot.rt_diag_counts_buf) {
                        std::memset([slot.rt_diag_counts_buf contents], 0, sizeof(uint32_t) * 8u);
                        frame_rt_diag_buf = slot.rt_diag_counts_buf;
                        frame_rt_diag_ran = true;
                    }
                }
                id<MTLComputeCommandEncoder> cenc = newComputeEncoder(cb);
                const MTLSize rtTg = MTLSizeMake(8, 8, 1);
                const MTLSize giGroups = MTLSizeMake((rt_out_tex_.width + 7u) / 8u, (rt_out_tex_.height + 7u) / 8u, 1);
                const MTLSize raGroups = MTLSizeMake((rt_refl_ao_raw_tex_.width + 7u) / 8u, (rt_refl_ao_raw_tex_.height + 7u) / 8u, 1);
                uint32_t rt_params[4] = {frame_rt_seq, rt_instance_meta_count_, eff_max_refl_bounces, eff_gi_cands};

                if (!rt_blas_res.empty()) {
                    [cenc useResources:rt_blas_res.data() count:rt_blas_res.size() usage:MTLResourceUsageRead];
                }
                if (!rt_bindless_resources_.empty()) {
                    [cenc useResources:rt_bindless_resources_.data() count:rt_bindless_resources_.size() usage:MTLResourceUsageRead];
                } else if (white_tex_) {
                    [cenc useResource:white_tex_ usage:MTLResourceUsageRead];
                }

                if (use_decoupled_rt) {
                    // Step A: Quarter-res Decoupled Infinite-Bounce Diffuse RTGI (prev-frame lit feedback + 3D Surface Cache)
                    if (enable_rt_multibounce && eff_gi_cands > 0u) {
                        const bool prev_lit_ok = taa_initialized_ && (taa_hist_tex_[taa_hist_idx_] != nil) && !camera_cut;
                        uint32_t gi_params[4] = {rt_params[0], rt_params[1], rt_params[2], rt_params[3] | (prev_lit_ok ? 0x10000u : 0u)};
                        const bool rt_sc_active = (surface_cache_u_.bounds_min[3] > 0.5f) && (probe_sh_tex_[0] != nil);
                        [cenc setComputePipelineState:rt_diffuse_gi_pso_];
                        [cenc setBuffer:frame_cb offset:0 atIndex:0];
                        [cenc setAccelerationStructure:rt_tlas_ atBufferIndex:1];
                        [cenc setBytes:gi_params length:sizeof(gi_params) atIndex:2];
                        [cenc setBuffer:rt_instance_meta_buf_ offset:0 atIndex:3];
                        [cenc setBytes:&surface_cache_u_ length:sizeof(surface_cache_u_) atIndex:4];
                        [cenc setBuffer:rt_instance_geom_buf_ offset:0 atIndex:5];
                        [cenc setTexture:depth_tex_ atIndex:0];
                        [cenc setTexture:normal_rough_tex_ atIndex:1];
                        [cenc setTexture:hdr_color_tex_ atIndex:2];
                        [cenc setTexture:rt_out_tex_ atIndex:3];
                        [cenc setTexture:rt_restir_init_rad_ atIndex:4];
                        [cenc setTexture:rt_restir_init_meta_ atIndex:5];
                        [cenc setTexture:(prev_lit_ok ? taa_hist_tex_[taa_hist_idx_] : hdr_color_tex_) atIndex:6];
                        [cenc setTexture:(rt_sc_active ? probe_sh_tex_[0] : dummy_probe_sh0_tex_) atIndex:7];
                        [cenc setTexture:(rt_sc_active ? probe_sh_tex_[1] : dummy_probe_sh_zero_tex_) atIndex:8];
                        [cenc setTexture:(rt_sc_active ? probe_sh_tex_[2] : dummy_probe_sh_zero_tex_) atIndex:9];
                        [cenc setTexture:(rt_sc_active ? probe_sh_tex_[3] : dummy_probe_sh_zero_tex_) atIndex:10];
                        [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                        [cenc setSamplerState:clamp_linear_sampler_ atIndex:1];
                        [cenc dispatchThreadgroups:giGroups threadsPerThreadgroup:rtTg];
                    }

                    // Step A2: Half-res (1/div) Sharp Glossy RT Reflections (0.06 <= rough < 0.35) + 2-Ray Sky/Cavity AO
                    // Issue #152: When enable_rt_low_gi_preserve is active on Low, reuses the existing sky-vis ray
                    // (ZERO extra rays!) to write energy-matched Low diffuse fill directly to rt_out_tex_.
                    const bool ra_sc_active = (surface_cache_u_.bounds_min[3] > 0.5f) && (probe_sh_tex_[0] != nil);
                    uint32_t ra_params[4] = {frame_rt_seq, rt_instance_meta_count_, eff_max_refl_bounces,
                                             enable_rt_low_gi_preserve ? 1u : 0u};
                    [cenc setComputePipelineState:rt_refl_ao_pso_];
                    [cenc setBuffer:frame_cb offset:0 atIndex:0];
                    [cenc setAccelerationStructure:rt_tlas_ atBufferIndex:1];
                    [cenc setBytes:ra_params length:sizeof(ra_params) atIndex:2];
                    [cenc setBuffer:rt_instance_meta_buf_ offset:0 atIndex:3];
                    [cenc setBuffer:rt_instance_geom_buf_ offset:0 atIndex:4];
                    [cenc setBytes:&surface_cache_u_ length:sizeof(surface_cache_u_) atIndex:5];
                    [cenc setTexture:depth_tex_ atIndex:0];
                    [cenc setTexture:normal_rough_tex_ atIndex:1];
                    [cenc setTexture:hdr_color_tex_ atIndex:2];
                    [cenc setTexture:shadow_depth_tex_ atIndex:3];
                    [cenc setTexture:(sky_ibl_cubemap_ ? sky_ibl_cubemap_ : dummy_sky_cubemap_) atIndex:4];
                    [cenc setTexture:rt_refl_ao_raw_tex_ atIndex:5];
                    [cenc setTexture:(enable_rt_low_gi_preserve ? rt_out_tex_ : (dummy_write_tex_ ? dummy_write_tex_ : rt_out_tex_)) atIndex:6];
                    [cenc setTexture:(ra_sc_active ? probe_sh_tex_[0] : dummy_probe_sh0_tex_) atIndex:7];
                    [cenc setTexture:(ra_sc_active ? probe_sh_tex_[1] : dummy_probe_sh_zero_tex_) atIndex:8];
                    [cenc setTexture:(ra_sc_active ? probe_sh_tex_[2] : dummy_probe_sh_zero_tex_) atIndex:9];
                    [cenc setTexture:(ra_sc_active ? probe_sh_tex_[3] : dummy_probe_sh_zero_tex_) atIndex:10];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                    [cenc setSamplerState:clamp_linear_sampler_ atIndex:1];
                    [cenc dispatchThreadgroups:raGroups threadsPerThreadgroup:rtTg];
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                    const uint32_t ra_read = rt_refl_ao_idx_;
                    const uint32_t ra_write = 1u - ra_read;
                    uint32_t ra_dparams[4] = {(rt_refl_ao_initialized_ && !camera_cut) ? 0u : 1u, 0u, 0u, 0u};
                    [cenc setComputePipelineState:rt_refl_ao_denoise_pso_];
                    [cenc setBuffer:frame_cb offset:0 atIndex:0];
                    [cenc setBytes:ra_dparams length:sizeof(ra_dparams) atIndex:1];
                    [cenc setTexture:rt_refl_ao_raw_tex_ atIndex:0];
                    [cenc setTexture:rt_refl_ao_hist_[ra_read] atIndex:1];
                    [cenc setTexture:depth_tex_ atIndex:2];
                    [cenc setTexture:normal_rough_tex_ atIndex:3];
                    [cenc setTexture:rt_prev_depth_tex_ atIndex:4];
                    [cenc setTexture:rt_prev_normal_tex_ atIndex:5];
                    [cenc setTexture:rt_refl_ao_hist_[ra_write] atIndex:6];
                    [cenc setSamplerState:clamp_linear_sampler_ atIndex:0];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:1];
                    [cenc dispatchThreadgroups:raGroups threadsPerThreadgroup:rtTg];

                    rt_refl_ao_idx_ = ra_write;
                    rt_refl_ao_initialized_ = true;
                    final_rt_refl_ao_tex = rt_refl_ao_hist_[ra_write];
                } else {
                    // Legacy / Issue #123 diagnostic exact query-counting path
                    if (enable_rt_multibounce) {
                        [cenc setComputePipelineState:(frame_rt_diag_ran ? rt_diag_multi_bounce_pso_ : rt_multi_bounce_pso_)];
                        [cenc setBuffer:frame_cb offset:0 atIndex:0];
                        [cenc setAccelerationStructure:rt_tlas_ atBufferIndex:1];
                        [cenc setBytes:rt_params length:sizeof(rt_params) atIndex:2];
                        [cenc setBuffer:rt_instance_meta_buf_ offset:0 atIndex:3];
                        if (frame_rt_diag_ran) {
                            [cenc setBuffer:frame_rt_diag_buf offset:0 atIndex:4];
                        }
                        [cenc setBuffer:rt_instance_geom_buf_ offset:0 atIndex:5];
                        [cenc setTexture:rt_restir_init_rad_ atIndex:4];
                        [cenc setTexture:rt_restir_init_meta_ atIndex:5];
                    } else {
                        [cenc setComputePipelineState:(frame_rt_diag_ran ? rt_diag_trace_pso_ : rt_trace_pso_)];
                        [cenc setBuffer:frame_cb offset:0 atIndex:0];
                        [cenc setAccelerationStructure:rt_tlas_ atBufferIndex:1];
                        if (frame_rt_diag_ran) {
                            [cenc setBuffer:frame_rt_diag_buf offset:0 atIndex:2];
                        }
                    }
                    [cenc setTexture:depth_tex_ atIndex:0];
                    [cenc setTexture:normal_rough_tex_ atIndex:1];
                    [cenc setTexture:hdr_color_tex_ atIndex:2];
                    [cenc setTexture:rt_out_tex_ atIndex:3];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                    [cenc dispatchThreadgroups:giGroups threadsPerThreadgroup:rtTg];
                }

                if (enable_rt_restir) {
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];
                    const uint32_t r_read = rt_restir_idx_;
                    const uint32_t r_write = 1u - r_read;
                    uint32_t r_tparams[4] = {(rt_restir_initialized_ && !camera_cut) ? 0u : 1u,
                                             rt_frame_counter_, 0u, 0u};
                    [cenc setComputePipelineState:rt_restir_temporal_pso_];
                    [cenc setBuffer:frame_cb offset:0 atIndex:0];
                    [cenc setBytes:r_tparams length:sizeof(r_tparams) atIndex:1];
                    [cenc setTexture:rt_restir_init_rad_ atIndex:0];
                    [cenc setTexture:rt_restir_init_meta_ atIndex:1];
                    [cenc setTexture:rt_restir_rad_[r_read] atIndex:2];
                    [cenc setTexture:rt_restir_meta_[r_read] atIndex:3];
                    [cenc setTexture:depth_tex_ atIndex:4];
                    [cenc setTexture:normal_rough_tex_ atIndex:5];
                    [cenc setTexture:rt_prev_depth_tex_ atIndex:6];
                    [cenc setTexture:rt_prev_normal_tex_ atIndex:7];
                    [cenc setTexture:rt_restir_rad_[r_write] atIndex:8];
                    [cenc setTexture:rt_restir_meta_[r_write] atIndex:9];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                    [cenc dispatchThreadgroups:giGroups threadsPerThreadgroup:rtTg];
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                    uint32_t r_sparams[4] = {rt_frame_counter_, use_decoupled_rt ? 10u : 14u, use_decoupled_rt ? 1u : 0u, 0u};
                    [cenc setComputePipelineState:rt_restir_spatial_pso_];
                    [cenc setBytes:r_sparams length:sizeof(r_sparams) atIndex:0];
                    [cenc setTexture:rt_out_tex_ atIndex:0];
                    [cenc setTexture:rt_restir_rad_[r_write] atIndex:1];
                    [cenc setTexture:rt_restir_meta_[r_write] atIndex:2];
                    [cenc setTexture:depth_tex_ atIndex:3];
                    [cenc setTexture:normal_rough_tex_ atIndex:4];
                    [cenc setTexture:rt_denoise_tex_[1] atIndex:5];
                    [cenc setTexture:rt_restir_rad_[r_read] atIndex:6];
                    [cenc setTexture:rt_restir_meta_[r_read] atIndex:7];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                    [cenc dispatchThreadgroups:giGroups threadsPerThreadgroup:rtTg];

                    rt_restir_idx_ = r_read;
                    rt_restir_initialized_ = true;
                    final_rt_tex = rt_denoise_tex_[1];
                } else {
                    rt_restir_initialized_ = false;
                }

                if (enable_rt_denoise) {
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];
                    const uint32_t read_idx = rt_svgf_hist_idx_;
                    const uint32_t write_idx = 1u - read_idx;
                    uint32_t svgf_params[4] = {(rt_svgf_initialized_ && !camera_cut) ? 0u : 1u, 0u, 0u, 0u};

                    [cenc setComputePipelineState:rt_svgf_temporal_pso_];
                    [cenc setBuffer:frame_cb offset:0 atIndex:0];
                    [cenc setBytes:svgf_params length:sizeof(svgf_params) atIndex:1];
                    [cenc setTexture:(enable_rt_restir ? rt_denoise_tex_[1] : rt_out_tex_) atIndex:0];
                    [cenc setTexture:rt_hist_tex_[read_idx] atIndex:1];
                    [cenc setTexture:rt_moments_tex_[read_idx] atIndex:2];
                    [cenc setTexture:depth_tex_ atIndex:3];
                    [cenc setTexture:normal_rough_tex_ atIndex:4];
                    [cenc setTexture:rt_prev_depth_tex_ atIndex:5];
                    [cenc setTexture:rt_prev_normal_tex_ atIndex:6];
                    [cenc setTexture:rt_hist_tex_[write_idx] atIndex:7];
                    [cenc setTexture:rt_moments_tex_[write_idx] atIndex:8];
                    [cenc setSamplerState:clamp_linear_sampler_ atIndex:0];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:1];
                    [cenc dispatchThreadgroups:giGroups threadsPerThreadgroup:rtTg];
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                    const int atrous_passes = use_decoupled_rt ? 2 : 3;
                    const uint32_t step_sizes[3] = {1u, 2u, 4u};
                    id<MTLTexture> atrous_src[3] = {rt_hist_tex_[write_idx], rt_denoise_tex_[0], rt_denoise_tex_[1]};
                    id<MTLTexture> atrous_dst[3] = {rt_denoise_tex_[0],      rt_denoise_tex_[1], rt_denoise_tex_[0]};
                    [cenc setComputePipelineState:rt_svgf_atrous_pso_];
                    [cenc setTexture:rt_moments_tex_[write_idx] atIndex:1];
                    [cenc setTexture:depth_tex_ atIndex:2];
                    [cenc setTexture:normal_rough_tex_ atIndex:3];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                    for (int ap = 0; ap < atrous_passes; ++ap) {
                        uint32_t sinfo[4] = {step_sizes[ap], 0u, 0u, 0u};
                        [cenc setBytes:sinfo length:sizeof(sinfo) atIndex:0];
                        [cenc setTexture:atrous_src[ap] atIndex:0];
                        [cenc setTexture:atrous_dst[ap] atIndex:4];
                        [cenc dispatchThreadgroups:giGroups threadsPerThreadgroup:rtTg];
                        [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];
                    }

                    final_rt_tex = atrous_dst[atrous_passes - 1];
                    rt_svgf_hist_idx_ = write_idx;
                    rt_svgf_initialized_ = true;
                } else {
                    rt_svgf_initialized_ = false;
                }

                // Update depth/normal history (sized from rt_prev_depth_tex_) for next frame's ReSTIR, SVGF, Soft Sun Shadow & Refl/AO temporal reprojection
                if ((use_decoupled_rt || enable_rt_restir || enable_rt_denoise || enable_rt_soft_sun || enable_restir_di) && rt_copy_gbuf_pso_ && rt_prev_depth_tex_ && rt_prev_normal_tex_) {
                    const MTLSize gbGroups = MTLSizeMake((rt_prev_depth_tex_.width + 7u) / 8u, (rt_prev_depth_tex_.height + 7u) / 8u, 1);
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];
                    [cenc setComputePipelineState:rt_copy_gbuf_pso_];
                    [cenc setTexture:depth_tex_ atIndex:0];
                    [cenc setTexture:normal_rough_tex_ atIndex:1];
                    [cenc setTexture:rt_prev_depth_tex_ atIndex:2];
                    [cenc setTexture:rt_prev_normal_tex_ atIndex:3];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                    [cenc dispatchThreadgroups:gbGroups threadsPerThreadgroup:rtTg];
                }
                [cenc endEncoding];
            } else {
                // Issue #152: Reset RT temporal history whenever RT is inactive so re-enabling RT never blends stale frames.
                rt_svgf_initialized_ = false;
                rt_restir_initialized_ = false;
                rt_refl_ao_initialized_ = false;
                if ((enable_rt_soft_sun || enable_restir_di) && rt_copy_gbuf_pso_ && rt_prev_depth_tex_ && rt_prev_normal_tex_) {
                    id<MTLComputeCommandEncoder> cenc = newComputeEncoder(cb);
                    const MTLSize rtTg = MTLSizeMake(8, 8, 1);
                    const MTLSize gbGroups = MTLSizeMake((rt_prev_depth_tex_.width + 7u) / 8u, (rt_prev_depth_tex_.height + 7u) / 8u, 1);
                    [cenc setComputePipelineState:rt_copy_gbuf_pso_];
                    [cenc setTexture:depth_tex_ atIndex:0];
                    [cenc setTexture:normal_rough_tex_ atIndex:1];
                    [cenc setTexture:rt_prev_depth_tex_ atIndex:2];
                    [cenc setTexture:rt_prev_normal_tex_ atIndex:3];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                    [cenc dispatchThreadgroups:gbGroups threadsPerThreadgroup:rtTg];
                    [cenc endEncoding];
                }
            }
            markPass("HardwareRayTracing", tp);

            // Pass 3c: Optional 3D Froxel Volumetric Fog (160x90x64, lazy allocation)
            tp = beginPassTiming();
            const bool want_froxel = ((aaa_flags & 128u) != 0u) && froxel_inject_pso_ && froxel_integrate_pso_;
            if (want_froxel) {
                EnsureFroxelTargets();
            }
            const bool enable_froxel_fog = want_froxel && froxel_scatter_tex_ && froxel_accum_tex_;
            if (enable_froxel_fog) {
                id<MTLComputeCommandEncoder> cenc = newComputeEncoder(cb);
                [cenc setComputePipelineState:froxel_inject_pso_];
                [cenc setBuffer:frame_cb offset:0 atIndex:0];
                [cenc setTexture:shadow_depth_tex_ atIndex:0];
                [cenc setTexture:froxel_scatter_tex_ atIndex:1];
                [cenc dispatchThreadgroups:MTLSizeMake(20, 12, 16) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
                [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                [cenc setComputePipelineState:froxel_integrate_pso_];
                [cenc setTexture:froxel_scatter_tex_ atIndex:0];
                [cenc setTexture:froxel_accum_tex_ atIndex:1];
                [cenc dispatchThreadgroups:MTLSizeMake(20, 12, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [cenc endEncoding];
            }
            markPass("VolumetricFogFroxels", tp);

            // Pass 4: Compute VioGI Indirect Bounce + GPU SDF DFAO + Hardware RT (Diffuse GI + Sharp Mirror/Glossy Refl + Sky AO) + Froxel Fog + GTAO -> hdr_lit_tex_
            // Running VioGI+RT in compute shares Apple Silicon's compute RT stack pool (saves ~1.18 GB peak VRAM vs fragment RT!)
            tp = beginPassTiming();
            {
                SdfGiUniformsGpu sdf_u{};
                sdf_u.bounds_min[0] = static_cast<float>(sdf_bounds_min_.X);
                sdf_u.bounds_min[1] = static_cast<float>(sdf_bounds_min_.Y);
                sdf_u.bounds_min[2] = static_cast<float>(sdf_bounds_min_.Z);
                sdf_u.bounds_min[3] = has_global_sdf_ ? 1.0f : 0.0f;
                sdf_u.bounds_max[0] = static_cast<float>(sdf_bounds_max_.X);
                sdf_u.bounds_max[1] = static_cast<float>(sdf_bounds_max_.Y);
                sdf_u.bounds_max[2] = static_cast<float>(sdf_bounds_max_.Z);
                sdf_u.bounds_max[3] = enable_rt ? (use_decoupled_rt ? 2.0f : 1.0f) : 0.0f;
                const bool use_viogi_rt = use_decoupled_rt && viogi_rt_compute_pso_ && rt_tlas_ && rt_instance_meta_buf_ && (eff_max_refl_bounces >= 1u);
                if (viogi_compute_pso_ || use_viogi_rt) {
                    id<MTLComputeCommandEncoder> venc = newComputeEncoder(cb);
                    if (enable_gtao && transient_fence_) [venc waitForFence:transient_fence_];
                    [venc setComputePipelineState:(use_viogi_rt ? viogi_rt_compute_pso_ : viogi_compute_pso_)];
                    [venc setBuffer:frame_cb offset:0 atIndex:0];
                    [venc setBytes:&sdf_u length:sizeof(sdf_u) atIndex:1];
                    if (use_viogi_rt) {
                        uint32_t rt_meta_u[4] = {rt_instance_meta_count_, eff_max_refl_bounces, 0u, 0u};
                        [venc setBytes:rt_meta_u length:sizeof(rt_meta_u) atIndex:2];
                        [venc setAccelerationStructure:rt_tlas_ atBufferIndex:3];
                        [venc setBuffer:rt_instance_meta_buf_ offset:0 atIndex:4];
                        [venc setBuffer:rt_instance_geom_buf_ offset:0 atIndex:5];
                        [venc setTexture:shadow_depth_tex_ atIndex:9];
                        [venc setTexture:(sky_ibl_cubemap_ ? sky_ibl_cubemap_ : dummy_sky_cubemap_) atIndex:10];
                        if (!rt_blas_res.empty()) {
                            [venc useResources:rt_blas_res.data()
                                         count:rt_blas_res.size()
                                         usage:MTLResourceUsageRead];
                        }
                        if (!rt_bindless_resources_.empty()) {
                            [venc useResources:rt_bindless_resources_.data()
                                         count:rt_bindless_resources_.size()
                                         usage:MTLResourceUsageRead];
                        } else if (white_tex_) {
                            [venc useResource:white_tex_ usage:MTLResourceUsageRead];
                        }
                    }
                    [venc setTexture:hdr_color_tex_ atIndex:0];
                    [venc setTexture:normal_rough_tex_ atIndex:1];
                    [venc setTexture:depth_tex_ atIndex:2];
                    [venc setTexture:(enable_gtao ? gtao_blur_tex_ : white_tex_) atIndex:3];
                    [venc setTexture:(global_sdf_tex_ ? global_sdf_tex_ : dummy_sdf_tex_) atIndex:4];
                    [venc setTexture:(enable_rt ? final_rt_tex : white_tex_) atIndex:5];
                    [venc setTexture:(enable_froxel_fog ? froxel_accum_tex_ : dummy_froxel_tex_) atIndex:6];
                    [venc setTexture:rt_recv_tex_ atIndex:7];
                    [venc setTexture:(use_decoupled_rt ? final_rt_refl_ao_tex : white_tex_) atIndex:8];
                    [venc setTexture:hdr_lit_tex_ atIndex:11];
                    [venc setSamplerState:clamp_linear_sampler_ atIndex:0];
                    [venc dispatchThreadgroups:MTLSizeMake((hdr_lit_tex_.width + 7u) / 8u, (hdr_lit_tex_.height + 7u) / 8u, 1)
                         threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [venc endEncoding];
                } else {
                    MTLRenderPassDescriptor* vpd = [MTLRenderPassDescriptor renderPassDescriptor];
                    vpd.colorAttachments[0].texture = hdr_lit_tex_;
                    vpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                    vpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    attachRenderTimestamps(vpd);
                    id<MTLRenderCommandEncoder> venc = [cb renderCommandEncoderWithDescriptor:vpd];
                    if (enable_gtao && transient_fence_) [venc waitForFence:transient_fence_ beforeStages:MTLRenderStageFragment];
                    [venc setRenderPipelineState:viogi_pso_];
                    [venc setFragmentBuffer:frame_cb offset:0 atIndex:0];
                    [venc setFragmentBytes:&sdf_u length:sizeof(sdf_u) atIndex:1];
                    [venc setFragmentTexture:hdr_color_tex_ atIndex:0];
                    [venc setFragmentTexture:normal_rough_tex_ atIndex:1];
                    [venc setFragmentTexture:depth_tex_ atIndex:2];
                    [venc setFragmentTexture:(enable_gtao ? gtao_blur_tex_ : white_tex_) atIndex:3];
                    [venc setFragmentTexture:(global_sdf_tex_ ? global_sdf_tex_ : dummy_sdf_tex_) atIndex:4];
                    [venc setFragmentTexture:(enable_rt ? final_rt_tex : white_tex_) atIndex:5];
                    [venc setFragmentTexture:(enable_froxel_fog ? froxel_accum_tex_ : dummy_froxel_tex_) atIndex:6];
                    [venc setFragmentTexture:rt_recv_tex_ atIndex:7];
                    [venc setFragmentTexture:(use_decoupled_rt ? final_rt_refl_ao_tex : white_tex_) atIndex:8];
                    [venc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                    [venc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [venc endEncoding];
                }
            }
            markPass("VioGI_SSR_Composite", tp);

            // Issue #67: Ping-pong current_hdr <-> scratch_hdr (eliminates full-screen HDR blit copies!)
            id<MTLTexture> current_hdr = hdr_lit_tex_;
            id<MTLTexture> scratch_hdr = nil;

            // Pass 4-SparseGI: Half-Res Hardware-Filtered 3D R16Float Brick Atlas + Full-Res Joint Bilateral Upsample (#73)
            const bool want_sparse_gi = (sparse_sdf_hdr_.brick_grid_dims[3] != 0u || sparse_sdf_hdr_.probe_params[3] > 0.5f) &&
                                        sparse_gi_gather_pso_ && sparse_gi_bilateral_pso_ &&
                                        sparse_brick_table_buf_ && sparse_brick_atlas_tex_ &&
                                        sparse_probes_buf_ && sparse_probe_hash_buf_;
            if (want_sparse_gi) {
                EnsureCloudAndSparseGiTargets(true, false);
                if (sparse_gi_raw_tex_ && hdr_cloud_tmp_tex_) {
                    scratch_hdr = (current_hdr == hdr_lit_tex_) ? hdr_cloud_tmp_tex_ : hdr_lit_tex_;
                    tp = beginPassTiming();
                    id<MTLComputeCommandEncoder> sgi_enc = newComputeEncoder(cb);
                    const NSUInteger sgi_w = sparse_gi_raw_tex_.width;
                    const NSUInteger sgi_h = sparse_gi_raw_tex_.height;
                    [sgi_enc setComputePipelineState:sparse_gi_gather_pso_];
                    [sgi_enc setBuffer:frame_cb offset:0 atIndex:0];
                    [sgi_enc setBytes:&sparse_sdf_hdr_ length:sizeof(sparse_sdf_hdr_) atIndex:1];
                    [sgi_enc setBuffer:sparse_brick_table_buf_ offset:0 atIndex:2];
                    [sgi_enc setBuffer:sparse_probes_buf_ offset:0 atIndex:3];
                    [sgi_enc setBuffer:sparse_probe_hash_buf_ offset:0 atIndex:4];
                    [sgi_enc setTexture:normal_rough_tex_ atIndex:0];
                    [sgi_enc setTexture:depth_tex_ atIndex:1];
                    [sgi_enc setTexture:sparse_gi_raw_tex_ atIndex:2];
                    [sgi_enc setTexture:sparse_brick_atlas_tex_ atIndex:3];
                    [sgi_enc dispatchThreadgroups:MTLSizeMake((sgi_w + 15u) / 16u, (sgi_h + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [sgi_enc memoryBarrierWithScope:MTLBarrierScopeTextures];

                    [sgi_enc setComputePipelineState:sparse_gi_bilateral_pso_];
                    [sgi_enc setTexture:current_hdr atIndex:0];
                    [sgi_enc setTexture:sparse_gi_raw_tex_ atIndex:1];
                    [sgi_enc setTexture:normal_rough_tex_ atIndex:2];
                    [sgi_enc setTexture:depth_tex_ atIndex:3];
                    [sgi_enc setTexture:scratch_hdr atIndex:4];
                    [sgi_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((render_w_ + 15) / 16),
                                                              static_cast<NSUInteger>((render_h_ + 15) / 16), 1)
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [sgi_enc endEncoding];
                    std::swap(current_hdr, scratch_hdr);
                    markPass("SparseSdfRadianceCacheGI", tp);
                }
            }

            // Pass 4-Cloud: Optional 3D Perlin-Worley Volumetric Clouds (ping-pong, 0 HDR blit copy!)
            if (cloud_u_.altitude_coverage[3] > 0.5f && volumetric_clouds_3d_pso_) {
                EnsureCloudAndSparseGiTargets(false, true);
                if (cloud_noise_3d_tex_ && hdr_cloud_tmp_tex_) {
                    scratch_hdr = (current_hdr == hdr_lit_tex_) ? hdr_cloud_tmp_tex_ : hdr_lit_tex_;
                    tp = beginPassTiming();
                    if (!cloud_noise_3d_baked_ && cloud_noise_3d_pso_) {
                        id<MTLComputeCommandEncoder> cnenc = newComputeEncoder(cb);
                        [cnenc setComputePipelineState:cloud_noise_3d_pso_];
                        [cnenc setTexture:cloud_noise_3d_tex_ atIndex:0];
                        [cnenc dispatchThreadgroups:MTLSizeMake(16, 16, 16) threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
                        [cnenc endEncoding];
                        cloud_noise_3d_baked_ = true;
                    }
                    MTLRenderPassDescriptor* cpd = [MTLRenderPassDescriptor renderPassDescriptor];
                    cpd.colorAttachments[0].texture = scratch_hdr;
                    cpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                    cpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    attachRenderTimestamps(cpd);
                    id<MTLRenderCommandEncoder> cenc = [cb renderCommandEncoderWithDescriptor:cpd];
                    [cenc setRenderPipelineState:volumetric_clouds_3d_pso_];
                    [cenc setFragmentBuffer:frame_cb offset:0 atIndex:0];
                    [cenc setFragmentBytes:&cloud_u_ length:sizeof(cloud_u_) atIndex:1];
                    [cenc setFragmentTexture:current_hdr atIndex:0];
                    [cenc setFragmentTexture:depth_tex_ atIndex:1];
                    [cenc setFragmentTexture:cloud_noise_3d_tex_ atIndex:2];
                    [cenc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                    [cenc setFragmentSamplerState:linear_sampler_ atIndex:1];
                    [cenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [cenc endEncoding];
                    std::swap(current_hdr, scratch_hdr);
                    markPass("VolumetricClouds3D", tp);
                }
            }

            // Pass 4-Fluid: Optional 3D Eulerian Navier-Stokes Smoke & Fire Ray-March Composite
            if (fluid_u_.bounds_min[3] > 0.5f && fluid3d_raymarch_pso_ && fluid_vol_tex_) {
                tp = beginPassTiming();
                MTLRenderPassDescriptor* fpd = [MTLRenderPassDescriptor renderPassDescriptor];
                fpd.colorAttachments[0].texture = current_hdr;
                fpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                fpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                attachRenderTimestamps(fpd);
                id<MTLRenderCommandEncoder> fenc = [cb renderCommandEncoderWithDescriptor:fpd];
                [fenc setRenderPipelineState:fluid3d_raymarch_pso_];
                [fenc setFragmentBuffer:frame_cb offset:0 atIndex:0];
                [fenc setFragmentBytes:&fluid_u_ length:sizeof(fluid_u_) atIndex:1];
                [fenc setFragmentTexture:depth_tex_ atIndex:0];
                [fenc setFragmentTexture:fluid_vol_tex_ atIndex:1];
                [fenc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                [fenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [fenc endEncoding];
                markPass("Fluid3DRayMarch", tp);
            }

            // Pass 4a: Optional Native Apple MetalFX Hardware Temporal AA / Super-Resolution (#64, Phase 2 NativeAA)
            id<MTLTexture> resolved_hdr_for_post = current_hdr;
            tp = beginPassTiming();
            bool used_metalfx = false;
            const bool enable_taa_flag = ((aaa_flags & 8u) != 0u);
            const bool run_metalfx = (render_scale_ < 0.99f) ||
                                     (native_taa_enabled_ && enable_taa_flag && ((aaa_flags & kRhiAaaFlagDebugMaterialDecode) == 0u));
            if (run_metalfx && metalfx_scaler_ && motion_vec_pso_ && motion_vec_tex_ && upscaled_hdr_tex_) {
                if (@available(macOS 13.0, *)) {
                    const bool has_reactive = (reactive_mask_tex_ != nil);
                    uint32_t mv_flags[4] = {(ran_vel_pass && object_vel_tex_) ? 1u : 0u, has_reactive ? 1u : 0u, 0u, 0u};
                    id<MTLComputeCommandEncoder> menc = newComputeEncoder(cb);
                    [menc setComputePipelineState:motion_vec_pso_];
                    [menc setBuffer:frame_cb offset:0 atIndex:0];
                    [menc setBytes:mv_flags length:sizeof(mv_flags) atIndex:1];
                    [menc setTexture:depth_tex_ atIndex:0];
                    [menc setTexture:motion_vec_tex_ atIndex:1];
                    [menc setTexture:(ran_vel_pass && object_vel_tex_ ? object_vel_tex_ : white_tex_) atIndex:2];
                    [menc setTexture:(ran_vel_pass && actor_id_tex_ ? actor_id_tex_ : dummy_rvt_pt_tex_) atIndex:3];
                    [menc setTexture:(has_reactive ? reactive_mask_tex_ : upscaled_hdr_tex_) atIndex:4];
                    [menc setTexture:(normal_rough_tex_ ? normal_rough_tex_ : white_tex_) atIndex:5];
                    [menc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((render_w_ + 15) / 16),
                                                           static_cast<NSUInteger>((render_h_ + 15) / 16), 1)
                         threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [menc endEncoding];

                    metalfx_scaler_.colorTexture = current_hdr;
                    metalfx_scaler_.depthTexture = depth_tex_;
                    metalfx_scaler_.motionTexture = motion_vec_tex_;
                    metalfx_scaler_.outputTexture = upscaled_hdr_tex_;
                    metalfx_scaler_.inputContentWidth = static_cast<NSUInteger>(render_w_);
                    metalfx_scaler_.inputContentHeight = static_cast<NSUInteger>(render_h_);
                    metalfx_scaler_.depthReversed = NO;
                    if (@available(macOS 14.4, *)) {
                        if (has_reactive) {
                            metalfx_scaler_.reactiveMaskTexture = reactive_mask_tex_;
                        }
                    }
                    metalfx_scaler_.jitterOffsetX = frame.jitter_params[0] * static_cast<float>(render_w_) * 0.5f;
                    metalfx_scaler_.jitterOffsetY = -frame.jitter_params[1] * static_cast<float>(render_h_) * 0.5f;
                    metalfx_scaler_.motionVectorScaleX = 1.0f;
                    metalfx_scaler_.motionVectorScaleY = 1.0f;
                    metalfx_scaler_.reset = (!metalfx_history_valid_ || !taa_initialized_ || camera_cut || frame.jitter_params[2] <= 0.01f) ? YES : NO;
                    [metalfx_scaler_ encodeToCommandBuffer:cb];
                    resolved_hdr_for_post = upscaled_hdr_tex_;
                    used_metalfx = true;
                }
            }
            metalfx_history_valid_ = used_metalfx;
            if (used_metalfx) markPass("MetalFX_Upscale", tp);

            // Pass 4b: GPU Luminance Histogram Auto-Exposure (Eye Adaptation)
            tp = beginPassTiming();
            const bool enable_auto_exp = (aaa_flags & 32u) != 0u;
            if (enable_auto_exp && auto_exposure_hist_pso_ && auto_exposure_adapt_pso_ &&
                exposure_hist_buf_ && exposure_state_buf_) {
                id<MTLComputeCommandEncoder> cenc = newComputeEncoder(cb);
                [cenc setComputePipelineState:auto_exposure_hist_pso_];
                [cenc setTexture:current_hdr atIndex:0];
                [cenc setTexture:normal_rough_tex_ atIndex:1];
                [cenc setBuffer:exposure_hist_buf_ offset:0 atIndex:0];
                NSUInteger gx = static_cast<NSUInteger>((render_w_ + 1) / 2);
                NSUInteger gy = static_cast<NSUInteger>((render_h_ + 1) / 2);
                MTLSize tg = MTLSizeMake(16, 16, 1);
                MTLSize grid = MTLSizeMake((gx + 15) / 16, (gy + 15) / 16, 1);
                [cenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [cenc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [cenc setComputePipelineState:auto_exposure_adapt_pso_];
                [cenc setBuffer:exposure_hist_buf_ offset:0 atIndex:0];
                [cenc setBuffer:exposure_state_buf_ offset:0 atIndex:1];
                [cenc setBuffer:frame_cb offset:0 atIndex:2];
                [cenc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [cenc endEncoding];
            }
            markPass("AutoExposure", tp);

            // Pass 5: Multi-Pass Dual-Kawase HDR Bloom (Half -> Quarter -> Eighth -> Quarter -> Half)
            tp = beginPassTiming();
            id<MTLTexture> bloomResultTex = white_tex_;
            bool bloom_ran = false;
            if (enable_bloom && bloom_down_tex_[0] && bloom_up_tex_[0]) {
                bool need_fence_wait = (visbuf_ran && !transient_fence_waited && transient_fence_ != nil);
                auto encodeFs = [&](id<MTLTexture> dst, id<MTLRenderPipelineState> pso,
                                    id<MTLTexture> t0, id<MTLTexture> t1, bool bindFrame) {
                    MTLRenderPassDescriptor* pd = [MTLRenderPassDescriptor renderPassDescriptor];
                    pd.colorAttachments[0].texture = dst;
                    pd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                    pd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    attachRenderTimestamps(pd);
                    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pd];
                    if ((need_fence_wait || bloom_ran) && transient_fence_) {
                        [e waitForFence:transient_fence_ beforeStages:MTLRenderStageFragment];
                        need_fence_wait = false;
                        transient_fence_waited = true;
                    }
                    [e setRenderPipelineState:pso];
                    if (bindFrame) {
                        [e setFragmentBuffer:frame_cb offset:0 atIndex:0];
                        [e setFragmentBuffer:exposure_state_buf_ offset:0 atIndex:1];
                    }
                    [e setFragmentTexture:t0 atIndex:0];
                    if (t1) [e setFragmentTexture:t1 atIndex:1];
                    [e setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    if (transient_fence_) [e updateFence:transient_fence_ afterStages:MTLRenderStageFragment];
                    [e endEncoding];
                    bloom_ran = true;
                };
                encodeFs(bloom_down_tex_[0], bloom_thresh_pso_, resolved_hdr_for_post, nil, true);
                encodeFs(bloom_down_tex_[1], bloom_down_pso_, bloom_down_tex_[0], nil, false);
                encodeFs(bloom_down_tex_[2], bloom_down_pso_, bloom_down_tex_[1], nil, false);
                encodeFs(bloom_up_tex_[1], bloom_up_pso_, bloom_down_tex_[2], bloom_down_tex_[1], false);
                encodeFs(bloom_up_tex_[0], bloom_up_pso_, bloom_up_tex_[1], bloom_down_tex_[0], false);
                bloomResultTex = bloom_up_tex_[0];
            }
            markPass("DualKawaseBloom", tp);

            // Prepare HUD vertex buffer before Pass 6 so HUD merges into Pass 6's render pass (#67)!
            if (!hud_quads.empty()) {
                hud_scratch_.clear();
                hud_scratch_.reserve(hud_quads.size() * 6);
                float invW = 2.f / static_cast<float>(width_);
                float invH = 2.f / static_cast<float>(height_);
                for (const auto& q : hud_quads) {
                    float x0 = q.x * invW - 1.f;
                    float y0 = 1.f - q.y * invH;
                    float x1 = (q.x + q.w) * invW - 1.f;
                    float y1 = 1.f - (q.y + q.h) * invH;
                    HudVertexGpu v0{{x0, y0}, {q.u0, q.v0}, {q.r, q.g, q.b, q.a}, q.is_text, {0,0,0}};
                    HudVertexGpu v1{{x1, y0}, {q.u1, q.v0}, {q.r, q.g, q.b, q.a}, q.is_text, {0,0,0}};
                    HudVertexGpu v2{{x1, y1}, {q.u1, q.v1}, {q.r, q.g, q.b, q.a}, q.is_text, {0,0,0}};
                    HudVertexGpu v3{{x0, y1}, {q.u0, q.v1}, {q.r, q.g, q.b, q.a}, q.is_text, {0,0,0}};
                    hud_scratch_.push_back(v0); hud_scratch_.push_back(v1); hud_scratch_.push_back(v2);
                    hud_scratch_.push_back(v0); hud_scratch_.push_back(v2); hud_scratch_.push_back(v3);
                }
                size_t hbytes = sizeof(HudVertexGpu) * hud_scratch_.size();
                ensureSlotBuf(slot.hud_ring_buf, std::max<size_t>(hbytes, 65536u));
                std::memcpy([slot.hud_ring_buf contents], hud_scratch_.data(), hbytes);
            }

            // Issue #67: Acquire CAMetalDrawable as LATE as possible (right before Pass 6 final present!)
            id<CAMetalDrawable> drawable = nil;
            id<MTLTexture> colorTarget = offscreen_color_;
            if (!headless_ && drawable_layer) {
                CAMetalLayer* layer = (__bridge CAMetalLayer*)drawable_layer;
                drawable = [layer nextDrawable];
                if (drawable) colorTarget = drawable.texture;
            }
            if (!colorTarget) {
                if (frame_async_wait_val > 0u && last_async_cb_) {
                    // Drain already-committed async_cb before releasing frame slot semaphore to prevent slot overwrite race
                    [last_async_cb_ waitUntilCompleted];
                    last_async_cb_ = nil;
                }
                if (in_flight_sem_) dispatch_semaphore_signal(in_flight_sem_);
                return false;
            }

            // Pass 6 + Merged Pass 7 HUD: Single-RT Tonemap (when MetalFX active) or 2-RT VioTAA + ACES + HUD Overlay
            tp = beginPassTiming();
            {
                const bool single_rt_tonemap = (used_metalfx && tonemap_only_pso_ != nil) ||
                                               (!taa_hist_tex_[0] || !taa_hist_tex_[1]);
                const uint32_t read_idx = taa_hist_idx_;
                const uint32_t write_idx = 1u - read_idx;
                MTLRenderPassDescriptor* tpd = [MTLRenderPassDescriptor renderPassDescriptor];
                tpd.colorAttachments[0].texture = colorTarget;
                tpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                tpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                if (!single_rt_tonemap) {
                    tpd.colorAttachments[1].texture = taa_hist_tex_[write_idx];
                    tpd.colorAttachments[1].loadAction = MTLLoadActionDontCare;
                    tpd.colorAttachments[1].storeAction = MTLStoreActionStore;
                }
                attachRenderTimestamps(tpd);
                id<MTLRenderCommandEncoder> tenc = [cb renderCommandEncoderWithDescriptor:tpd];
                if (bloom_ran && transient_fence_) [tenc waitForFence:transient_fence_ beforeStages:MTLRenderStageFragment];
                if (single_rt_tonemap) {
                    [tenc setRenderPipelineState:tonemap_only_pso_];
                    [tenc setFragmentBuffer:frame_cb offset:0 atIndex:0];
                    [tenc setFragmentBuffer:exposure_state_buf_ offset:0 atIndex:1];
                    [tenc setFragmentTexture:resolved_hdr_for_post atIndex:0];
                    [tenc setFragmentTexture:depth_tex_ atIndex:2];
                    [tenc setFragmentTexture:bloomResultTex atIndex:3];
                    [tenc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                    [tenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                } else {
                    [tenc setRenderPipelineState:taa_tonemap_pso_];
                    [tenc setFragmentBuffer:frame_cb offset:0 atIndex:0];
                    [tenc setFragmentBuffer:exposure_state_buf_ offset:0 atIndex:1];
                    [tenc setFragmentTexture:resolved_hdr_for_post atIndex:0];
                    [tenc setFragmentTexture:taa_hist_tex_[read_idx] atIndex:1];
                    [tenc setFragmentTexture:depth_tex_ atIndex:2];
                    [tenc setFragmentTexture:bloomResultTex atIndex:3];
                    [tenc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                    [tenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    taa_hist_idx_ = write_idx;
                }

                // Issue #67: Draw HUD quads inside the SAME Pass 6 TBDR tile render pass (eliminates tile load/store!)
                if (!hud_quads.empty() && slot.hud_ring_buf) {
                    id<MTLRenderPipelineState> hpso = single_rt_tonemap ? hud_pso_ : (hud_mrt_pso_ ? hud_mrt_pso_ : hud_pso_);
                    if (hpso) {
                        [tenc setRenderPipelineState:hpso];
                        [tenc setVertexBuffer:slot.hud_ring_buf offset:0 atIndex:0];
                        [tenc setFragmentTexture:font_tex_ atIndex:0];
                        [tenc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                        size_t qstart = 0;
                        while (qstart < hud_quads.size()) {
                            const Uuid7 batch_tid = (hud_quads[qstart].is_text == 3u) ? hud_quads[qstart].texture_id : Uuid7{};
                            size_t qend = qstart + 1;
                            while (qend < hud_quads.size()) {
                                const Uuid7 next_tid = (hud_quads[qend].is_text == 3u) ? hud_quads[qend].texture_id : Uuid7{};
                                if (next_tid != batch_tid) break;
                                ++qend;
                            }
                            id<MTLTexture> img_tex = white_tex_;
                            if (batch_tid.IsValid()) {
                                auto tit = texture_cache_.find(batch_tid);
                                if (tit != texture_cache_.end() && tit->second) img_tex = tit->second;
                            }
                            [tenc setFragmentTexture:img_tex atIndex:1];
                            [tenc drawPrimitives:MTLPrimitiveTypeTriangle
                                     vertexStart:qstart * 6u
                                     vertexCount:(qend - qstart) * 6u];
                            qstart = qend;
                        }
                    }
                }
                [tenc endEncoding];
                taa_initialized_ = true;
            }
            markPass("VioTAA_ACES_Tonemap", tp);

            // Issue #155: In-command-buffer GPU blit into bounded staging ring when async capture is armed
            if (armed_capture_slot_idx_ >= 0 &&
                armed_capture_slot_idx_ < static_cast<int>(async_capture_slots_.size())) {
                const int cap_idx = armed_capture_slot_idx_;
                armed_capture_slot_idx_ = -1;
                auto& cap_slot = async_capture_slots_[static_cast<size_t>(cap_idx)];
                id<MTLTexture> cap_src = (colorTarget && ![colorTarget isFramebufferOnly]) ? colorTarget : nil;
                if (cap_src) {
                    const int cw = static_cast<int>(cap_src.width);
                    const int ch = static_cast<int>(cap_src.height);
                    const size_t bpr = (static_cast<size_t>(cw) * 4u + 255u) & ~static_cast<size_t>(255u);
                    const size_t need_bytes = bpr * static_cast<size_t>(ch);
                    if (!cap_slot.staging_buf || cap_slot.buf_bytes < need_bytes) {
                        if (cap_slot.buf_bytes > 0u && allocated_gpu_bytes_ >= cap_slot.buf_bytes) {
                            allocated_gpu_bytes_ -= cap_slot.buf_bytes;
                        }
                        cap_slot.staging_buf = [device_ newBufferWithLength:need_bytes options:MTLResourceStorageModeShared];
                        cap_slot.buf_bytes = cap_slot.staging_buf ? need_bytes : 0u;
                        allocated_gpu_bytes_ += cap_slot.buf_bytes;
                    }
                    if (cap_slot.staging_buf) {
                        id<MTLBlitCommandEncoder> cap_blit = [cb blitCommandEncoder];
                        [cap_blit copyFromTexture:cap_src
                                      sourceSlice:0
                                      sourceLevel:0
                                     sourceOrigin:MTLOriginMake(0, 0, 0)
                                       sourceSize:MTLSizeMake(static_cast<NSUInteger>(cw), static_cast<NSUInteger>(ch), 1)
                                         toBuffer:cap_slot.staging_buf
                                destinationOffset:0
                           destinationBytesPerRow:bpr
                         destinationBytesPerImage:need_bytes];
                        [cap_blit endEncoding];
                        cap_slot.width = cw;
                        cap_slot.height = ch;
                        cap_slot.bytes_per_row = bpr;
                        cap_slot.cb = cb;
                        cap_slot.armed = false;
                        cap_slot.submitted = true;
                        cap_slot.failed = false;
                    } else {
                        cap_slot.armed = false;
                        cap_slot.submitted = false;
                        cap_slot.failed = true;
                    }
                } else {
                    cap_slot.armed = false;
                    cap_slot.submitted = false;
                    cap_slot.failed = true;
                }
            }

            // Present directly without unconditional readback blit (#67, framebufferOnly = YES)
            if (drawable) {
                [cb presentDrawable:drawable];
            }

            // Publish pending placeholder ONLY before the first GPU frame completes (never splice stale GPU times onto new CPU times)
            {
                std::lock_guard<std::mutex> lk(stats_mutex_);
                if (last_resolved_timing_seq_ == 0u) {
                    last_pass_timings_.clear();
                    last_pass_timings_.reserve(pass_recs->size());
                    uint32_t total_encs = 0u;
                    for (const auto& r : *pass_recs) {
                        PassTimingEntry pe{};
                        pe.name = r.name;
                        pe.cpu_ms = r.cpu_ms;
                        pe.gpu_ms = 0.0;
                        pe.encoders_total = static_cast<uint32_t>(r.encoders.size());
                        for (const auto& e : r.encoders) {
                            if (e.kind == EGpuEncoderKind::Render) pe.render_encoders++;
                            else pe.compute_encoders++;
                        }
                        pe.source = pe.encoders_total == 0u ? EGpuPassTimingSource::NoGpuWork : EGpuPassTimingSource::Unavailable;
                        pe.coverage = EGpuPassTimingCoverage::None;
                        total_encs += pe.encoders_total;
                        last_pass_timings_.push_back(std::move(pe));
                    }
                    last_frame_timing_summary_ = GpuFrameTimingSummary{};
                    last_frame_timing_summary_.frame_sequence = this_frame_seq;
                    last_frame_timing_summary_.source = EGpuPassTimingSource::Unavailable;
                    last_frame_timing_summary_.coverage = EGpuPassTimingCoverage::None;
                    last_frame_timing_summary_.explicit_profiling_active = explicit_prof;
                    last_frame_timing_summary_.stage_boundary_counters_supported = supports_stage_timestamps_;
                    last_frame_timing_summary_.stage_boundary_counters_enabled = collect_counters;
                    last_frame_timing_summary_.pending_gpu_completion = true;
                    last_frame_timing_summary_.encoders_total = total_encs;
                }
            }

            // Paired CPU/GPU clock calibration: always bracket on explicit profiling, frame 0, or >=50ms cadence
            bool sampled_pre_cal = false;
            uint64_t cb_cpu0 = 0u;
            uint64_t cb_gpu0 = 0u;
            if (collect_counters) {
                bool need_cal = explicit_prof;
                if (!need_cal) {
                    std::lock_guard<std::mutex> lk(stats_mutex_);
                    const double now_s = FPlatformTime::Seconds();
                    need_cal = !has_clock_calibration_ || ((now_s - last_clock_cal_time_s_) >= 0.05);
                }
                if (need_cal) {
                    if (@available(macOS 10.15, *)) {
                        MTLTimestamp c0 = 0, g0 = 0;
                        [device_ sampleTimestamps:&c0 gpuTimestamp:&g0];
                        cb_cpu0 = static_cast<uint64_t>(c0);
                        cb_gpu0 = static_cast<uint64_t>(g0);
                        sampled_pre_cal = (cb_cpu0 > 0u && cb_gpu0 > 0u);
                    }
                }
            }

            // Capture per-slot handles for async GPU completion handler (zero CPU/GPU stall!)
            id<MTLDevice> cap_device = device_;
            id<MTLBuffer> cap_ind_counts = (frame_gpu_driven_stats.indirect_submitted > 0u) ? slot.indirect_counts_buf : nil;
            id<MTLBuffer> cap_vb_counters = visbuf_ran ? slot.visbuf_task_counters_buf : nil;
            id<MTLBuffer> cap_vb_stats = visbuf_ran ? slot.visbuf_stats_buf : nil;
            id<MTLCounterSampleBuffer> cap_counter_buf = (collect_counters && next_sample_idx > 0u) ? slot.counter_buf : nil;
            const uint32_t cap_sample_count = next_sample_idx;
            const bool cap_supports_stage_ts = supports_stage_timestamps_;
            const bool cap_counters_enabled = collect_counters;
            const bool cap_explicit_prof = explicit_prof;
            const bool cap_sampled_pre_cal = sampled_pre_cal;
            const uint64_t cap_cb_cpu0 = cb_cpu0;
            const uint64_t cap_cb_gpu0 = cb_gpu0;
            const uint32_t cap_vb_total_meshlets = frame_vb_total_meshlets;
            const bool cap_rt_diag_enabled = use_rt_diag;
            const bool cap_rt_diag_ran = frame_rt_diag_ran;
            const bool cap_rt_diag_used_mb = enable_rt_multibounce;
            const uint32_t cap_rt_diag_w = last_rt_internal_w_;
            const uint32_t cap_rt_diag_h = last_rt_internal_h_;
            id<MTLBuffer> cap_rt_diag_buf = frame_rt_diag_buf;
            dispatch_semaphore_t cap_sem = in_flight_sem_;
            MetalRHIDevice* self_ptr = this;

            [cb addCompletedHandler:^(id<MTLCommandBuffer> completedCb) {
                if (completedCb.status == MTLCommandBufferStatusError && completedCb.error) {
                    std::fprintf(stderr, "LogOooMetal: Error: Metal command buffer error: %s\n",
                                 completedCb.error.localizedDescription ? completedCb.error.localizedDescription.UTF8String : "unknown");
                }

                GpuIndirectStats done_ind = frame_gpu_driven_stats;
                if (done_ind.indirect_submitted > 0u && cap_ind_counts) {
                    uint32_t counts[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(counts, [cap_ind_counts contents], sizeof(counts));
                    done_ind.indirect_visible = counts[0] + counts[2];
                    done_ind.indirect_culled = (counts[1] >= counts[2]) ? (counts[1] - counts[2]) : 0u;
                    done_ind.two_phase_rescued = counts[2];
                    done_ind.two_phase_retested = counts[3];
                }

                GpuVisBufStats done_vb = frame_visbuf_stats;
                if (done_vb.visbuf_passes > 0u) {
                    if (cap_vb_counters) {
                        uint32_t vtc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                        std::memcpy(vtc, [cap_vb_counters contents], sizeof(vtc));
                        done_vb.tasks_hw_requested = vtc[0];
                        done_vb.tasks_sw_requested = vtc[1];
                        done_vb.tasks_hw_emitted   = vtc[2];
                        done_vb.tasks_sw_emitted   = vtc[3];
                        done_vb.tasks_dropped_overflow =
                            (vtc[0] > vtc[2] ? (vtc[0] - vtc[2]) : 0u) +
                            (vtc[1] > vtc[3] ? (vtc[1] - vtc[3]) : 0u);
                        // Report actual emitted work, never inflated raw requested counts (#126)
                        done_vb.meshlets_hw = vtc[2];
                        done_vb.meshlets_sw = vtc[3];
                        const uint32_t requested = vtc[0] + vtc[1];
                        done_vb.tasks_culled = (cap_vb_total_meshlets >= requested) ? (cap_vb_total_meshlets - requested) : 0u;
                        done_vb.culled_cluster_count = vtc[4];
                        done_vb.lod_selected_cluster_count = vtc[5];
                        if (done_vb.tasks_dropped_overflow > 0u) {
                            Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Error,
                                "VisBuf task overflow dropped " + std::to_string(done_vb.tasks_dropped_overflow) +
                                " visible meshlet tasks (hw_req=" + std::to_string(vtc[0]) +
                                " hw_emit=" + std::to_string(vtc[2]) +
                                " sw_req=" + std::to_string(vtc[1]) +
                                " sw_emit=" + std::to_string(vtc[3]) + ")");
                        }
                    }
                    if (cap_vb_stats) {
                        uint32_t vsc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                        std::memcpy(vsc, [cap_vb_stats contents], sizeof(vsc));
                        done_vb.sw_tris_rasterized = vsc[0];
                        done_vb.visbuf_pixels_shaded = vsc[1];
                        done_vb.tiles_classified = vsc[2];
                        done_vb.binned_tile_count = vsc[2];
                        done_vb.material_buckets_active = static_cast<uint32_t>(__builtin_popcount(vsc[3]));
                        done_vb.empty_tile_count = vsc[4];
                    }
                }

                GpuRtDiagnosticQueryCounts done_rt_diag{};
                if (cap_rt_diag_enabled) {
                    done_rt_diag.valid = true;
                    done_rt_diag.used_multibounce_kernel = cap_rt_diag_ran && cap_rt_diag_used_mb;
                    done_rt_diag.dispatch_width = cap_rt_diag_ran ? cap_rt_diag_w : 0u;
                    done_rt_diag.dispatch_height = cap_rt_diag_ran ? cap_rt_diag_h : 0u;
                    if (cap_rt_diag_ran && cap_rt_diag_buf) {
                        uint32_t rc[8] = {};
                        std::memcpy(rc, [cap_rt_diag_buf contents], sizeof(rc));
                        done_rt_diag.active_surface_samples     = rc[0];
                        done_rt_diag.sky_vis_queries            = rc[1];
                        done_rt_diag.short_ao_queries           = rc[2];
                        done_rt_diag.refl_primary_queries       = rc[3];
                        done_rt_diag.refl_second_bounce_queries = rc[4];
                        done_rt_diag.gi_candidate_queries       = rc[5];
                        done_rt_diag.secondary_vis_queries      = rc[6];
                        done_rt_diag.max_queries_single_sample  = rc[7];
                    }
                }

                double total_gpu_ms = 0.0;
                if (@available(macOS 10.15, *)) {
                    double g0 = [completedCb GPUStartTime];
                    double g1 = [completedCb GPUEndTime];
                    if (g1 > g0) total_gpu_ms = (g1 - g0) * 1000.0;
                }

                uint64_t cal_cpu0 = 0u, cal_cpu1 = 0u, cal_gpu0 = 0u, cal_gpu1 = 0u;
                if (cap_counters_enabled) {
                    if (cap_sampled_pre_cal && cap_device) {
                        if (@available(macOS 10.15, *)) {
                            MTLTimestamp c1 = 0, g1 = 0;
                            [cap_device sampleTimestamps:&c1 gpuTimestamp:&g1];
                            const uint64_t cb_cpu1 = static_cast<uint64_t>(c1);
                            const uint64_t cb_gpu1 = static_cast<uint64_t>(g1);
                            if (cb_gpu1 > cap_cb_gpu0 && cb_cpu1 > cap_cb_cpu0 && (cb_cpu1 - cap_cb_cpu0) >= 1000000ULL) {
                                cal_cpu0 = cap_cb_cpu0; cal_cpu1 = cb_cpu1;
                                cal_gpu0 = cap_cb_gpu0; cal_gpu1 = cb_gpu1;
                            } else if (self_ptr->init_cal_gpu0_ > 0u && self_ptr->init_cal_cpu0_ > 0u &&
                                       cb_gpu1 > self_ptr->init_cal_gpu0_ && cb_cpu1 > self_ptr->init_cal_cpu0_) {
                                cal_cpu0 = self_ptr->init_cal_cpu0_; cal_cpu1 = cb_cpu1;
                                cal_gpu0 = self_ptr->init_cal_gpu0_; cal_gpu1 = cb_gpu1;
                            } else if (cb_gpu1 > cap_cb_gpu0 && cb_cpu1 > cap_cb_cpu0) {
                                cal_cpu0 = cap_cb_cpu0; cal_cpu1 = cb_cpu1;
                                cal_gpu0 = cap_cb_gpu0; cal_gpu1 = cb_gpu1;
                            }
                        }
                        if (cal_gpu1 > cal_gpu0 && cal_cpu1 > cal_cpu0) {
                            std::lock_guard<std::mutex> lk(self_ptr->stats_mutex_);
                            self_ptr->cached_cal_cpu0_ = cal_cpu0;
                            self_ptr->cached_cal_cpu1_ = cal_cpu1;
                            self_ptr->cached_cal_gpu0_ = cal_gpu0;
                            self_ptr->cached_cal_gpu1_ = cal_gpu1;
                            self_ptr->has_clock_calibration_ = true;
                            self_ptr->last_clock_cal_time_s_ = FPlatformTime::Seconds();
                        }
                    } else {
                        std::lock_guard<std::mutex> lk(self_ptr->stats_mutex_);
                        if (self_ptr->has_clock_calibration_) {
                            cal_cpu0 = self_ptr->cached_cal_cpu0_;
                            cal_cpu1 = self_ptr->cached_cal_cpu1_;
                            cal_gpu0 = self_ptr->cached_cal_gpu0_;
                            cal_gpu1 = self_ptr->cached_cal_gpu1_;
                        }
                    }
                }

                std::vector<uint64_t> raw_ts;
                if (@available(macOS 11.0, *)) {
                    if (cap_counter_buf && cap_sample_count > 0u) {
                        NSData* raw = [cap_counter_buf resolveCounterRange:NSMakeRange(0, cap_sample_count)];
                        if (raw && raw.length >= cap_sample_count * sizeof(MTLCounterResultTimestamp)) {
                            const auto* ts = reinterpret_cast<const MTLCounterResultTimestamp*>(raw.bytes);
                            raw_ts.resize(cap_sample_count, kGpuCounterErrorValue);
                            for (uint32_t i = 0u; i < cap_sample_count; ++i) {
                                raw_ts[i] = (ts[i].timestamp == MTLCounterErrorValue) ? kGpuCounterErrorValue : static_cast<uint64_t>(ts[i].timestamp);
                            }
                        }
                    }
                }

                GpuStageTimingResolveInput resolve_in{};
                resolve_in.frame_sequence = this_frame_seq;
                resolve_in.stage_counters_supported = cap_supports_stage_ts;
                resolve_in.stage_counters_enabled = cap_counters_enabled;
                resolve_in.explicit_profiling_active = cap_explicit_prof;
                resolve_in.has_command_buffer_gpu_ms = (total_gpu_ms > 0.0);
                resolve_in.command_buffer_gpu_ms = total_gpu_ms;
                resolve_in.cpu_start_ns = cal_cpu0;
                resolve_in.cpu_end_ns = cal_cpu1;
                resolve_in.gpu_start_ticks = cal_gpu0;
                resolve_in.gpu_end_ticks = cal_gpu1;
                resolve_in.raw_timestamps = raw_ts.empty() ? nullptr : raw_ts.data();
                resolve_in.raw_timestamp_count = static_cast<uint32_t>(raw_ts.size());
                resolve_in.passes = *pass_recs;

                std::vector<PassTimingEntry> resolved_timings;
                GpuFrameTimingSummary resolved_summary{};
                ResolveGpuStagePassTimings(resolve_in, resolved_timings, resolved_summary);

                {
                    std::lock_guard<std::mutex> lk(self_ptr->stats_mutex_);
                    if (total_gpu_ms > 0.0) self_ptr->last_frame_gpu_ms_ = total_gpu_ms;
                    self_ptr->completed_gpu_frames_.emplace_back(this_frame_seq, total_gpu_ms);
                    while (self_ptr->completed_gpu_frames_.size() > 512u) {
                        self_ptr->completed_gpu_frames_.pop_front();
                    }
                    if (this_frame_seq >= self_ptr->last_resolved_timing_seq_) {
                        self_ptr->last_resolved_timing_seq_ = this_frame_seq;
                        self_ptr->last_pass_timings_ = std::move(resolved_timings);
                        self_ptr->last_frame_timing_summary_ = std::move(resolved_summary);
                    }
                    self_ptr->last_gpu_driven_stats_ = done_ind;
                    self_ptr->last_visbuf_stats_ = done_vb;
                    if (cap_rt_diag_enabled) {
                        self_ptr->last_rt_diag_counts_ = done_rt_diag;
                    }
                    uint64_t cur_seq = self_ptr->completed_frame_seq_.load(std::memory_order_relaxed);
                    while (cur_seq < this_frame_seq &&
                           !self_ptr->completed_frame_seq_.compare_exchange_weak(cur_seq, this_frame_seq, std::memory_order_release)) {}
                }
                self_ptr->frame_complete_cv_.notify_all();
                if (cap_sem) dispatch_semaphore_signal(cap_sem);
            }];

            if (gfx_read_done_event_ != nil) {
                if (@available(macOS 10.14, *)) {
                    [cb encodeSignalEvent:gfx_read_done_event_ value:++gfx_read_done_signal_val_];
                }
            }
            last_submitted_cb_ = cb;
            [cb commit];
            return true;
        }
    }

    // Issue #72/#68: RGBA16Float private 3D fluid volume + async batched upload
    bool UploadFluidVolume3D(int nx, int ny, int nz, const float* rgba32f,
                             const GpuFluidVolumeUniforms& uniforms) override {
        if (!initialized_ || !device_ || !rgba32f || nx <= 0 || ny <= 0 || nz <= 0) return false;
        @autoreleasepool {
            fluid_u_ = uniforms;
            if (!fluid_vol_tex_ ||
                fluid_vol_tex_.pixelFormat != MTLPixelFormatRGBA16Float ||
                static_cast<int>(fluid_vol_tex_.width) != nx ||
                static_cast<int>(fluid_vol_tex_.height) != ny ||
                static_cast<int>(fluid_vol_tex_.depth) != nz) {
                MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
                td.textureType = MTLTextureType3D;
                td.pixelFormat = MTLPixelFormatRGBA16Float;
                td.width = static_cast<NSUInteger>(nx);
                td.height = static_cast<NSUInteger>(ny);
                td.depth = static_cast<NSUInteger>(nz);
                td.mipmapLevelCount = 1;
                td.usage = MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModePrivate;
                fluid_vol_tex_ = [device_ newTextureWithDescriptor:td];
            }
            if (!fluid_vol_tex_) return false;
            const size_t total_elems = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz) * 4u;
            const size_t bytes = total_elems * sizeof(__fp16);
            id<MTLBuffer> staging = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!staging) return false;
            __fp16* dst = static_cast<__fp16*>([staging contents]);
            for (size_t i = 0; i < total_elems; ++i) dst[i] = static_cast<__fp16>(rgba32f[i]);
            const NSUInteger bpr = static_cast<NSUInteger>(nx) * 4u * sizeof(__fp16);
            const NSUInteger bpi = bpr * static_cast<NSUInteger>(ny);
            id<MTLBlitCommandEncoder> blit = EnsurePendingUploadBlit(bytes);
            if (!blit) return false;
            [blit copyFromBuffer:staging sourceOffset:0
               sourceBytesPerRow:bpr sourceBytesPerImage:bpi
                      sourceSize:MTLSizeMake(static_cast<NSUInteger>(nx), static_cast<NSUInteger>(ny), static_cast<NSUInteger>(nz))
                       toTexture:fluid_vol_tex_ destinationSlice:0 destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
            TrackPendingStagingBuffer(staging, bytes);
            return true;
        }
    }

    bool ConfigureVolumetricClouds(const GpuCloudUniforms& uniforms) override {
        cloud_u_ = uniforms;
        return true;
    }

    // Issue #68: Persistent ocean_wave_buf_ (eliminates per-step allocation)
    bool StepOceanWaveComputeGpu(const GpuOceanComputeParams& params,
                                 std::vector<float>& out_height_foam_rgba) override {
        if (!initialized_ || !device_ || !queue_ || !ocean_wave_compute_pso_ || params.grid_size == 0u) return false;
        @autoreleasepool {
            const uint32_t N = params.grid_size;
            const size_t total_floats = static_cast<size_t>(N) * static_cast<size_t>(N) * 4u;
            const size_t bytes = total_floats * sizeof(float);
            if (!ocean_wave_buf_ || ocean_wave_buf_.length < bytes) {
                ocean_wave_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            }
            if (!ocean_wave_buf_) return false;
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:ocean_wave_compute_pso_];
            [ce setBytes:&params length:sizeof(params) atIndex:0];
            [ce setBuffer:ocean_wave_buf_ offset:0 atIndex:1];
            [ce dispatchThreads:MTLSizeMake(N, N, 1)
          threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(16, N), std::min<NSUInteger>(16, N), 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            out_height_foam_rgba.resize(total_floats);
            std::memcpy(out_height_foam_rgba.data(), ocean_wave_buf_.contents, bytes);
            return true;
        }
    }

    // Issues #68/#69/#72: R16F div/press, single compute encoder + texture barriers, 4x4x4 shared-mem Jacobi, async commit!
    bool StepFluidSim3DGpu(const GpuFluidStepParams& step,
                           const GpuFluidVolumeUniforms& uniforms,
                           bool reset = false) override {
        if (!initialized_ || !device_ || !queue_ ||
            !fluid3d_inject_pso_ || !fluid3d_advect_pso_ || !fluid3d_div_pso_ ||
            !fluid3d_jacobi_pso_ || !fluid3d_project_pso_) return false;
        const uint32_t nx = std::clamp(step.dims[0], 8u, 128u);
        const uint32_t ny = std::clamp(step.dims[1], 8u, 128u);
        const uint32_t nz = std::clamp(step.dims[2], 8u, 128u);
        const uint32_t jiters = std::clamp(step.dims[3], 2u, 32u);
        @autoreleasepool {
            fluid_u_ = uniforms;
            auto makeTex3D = [&](MTLPixelFormat fmt) -> id<MTLTexture> {
                MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
                td.textureType = MTLTextureType3D;
                td.pixelFormat = fmt;
                td.width = nx; td.height = ny; td.depth = nz;
                td.mipmapLevelCount = 1;
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                td.storageMode = MTLStorageModePrivate;
                return [device_ newTextureWithDescriptor:td];
            };
            const bool need_alloc = reset || !fluid_vel_tex_[0] ||
                static_cast<uint32_t>(fluid_vel_tex_[0].width) != nx ||
                static_cast<uint32_t>(fluid_vel_tex_[0].height) != ny ||
                static_cast<uint32_t>(fluid_vel_tex_[0].depth) != nz;
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBuffer> init_zero_keepalive = nil;
            if (need_alloc) {
                fluid_vel_tex_[0] = makeTex3D(MTLPixelFormatRGBA16Float);
                fluid_vel_tex_[1] = makeTex3D(MTLPixelFormatRGBA16Float);
                fluid_scalar_tex_[0] = makeTex3D(MTLPixelFormatRGBA16Float);
                fluid_scalar_tex_[1] = makeTex3D(MTLPixelFormatRGBA16Float);
                fluid_curl_tex_ = makeTex3D(MTLPixelFormatRGBA16Float);
                fluid_div_tex_ = makeTex3D(MTLPixelFormatR16Float);
                fluid_press_tex_[0] = makeTex3D(MTLPixelFormatR16Float);
                fluid_press_tex_[1] = makeTex3D(MTLPixelFormatR16Float);
                if (!fluid_vel_tex_[0] || !fluid_scalar_tex_[0] || !fluid_press_tex_[0]) return false;
                const size_t zero_bytes = static_cast<size_t>(nx) * ny * nz * 8u;
                init_zero_keepalive = [device_ newBufferWithLength:zero_bytes options:MTLResourceStorageModeShared];
                if (init_zero_keepalive) {
                    std::memset(init_zero_keepalive.contents, 0, zero_bytes);
                    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                    id<MTLTexture> init_list[4] = {fluid_vel_tex_[0], fluid_vel_tex_[1], fluid_scalar_tex_[0], fluid_scalar_tex_[1]};
                    for (int ti = 0; ti < 4; ++ti) {
                        [be copyFromBuffer:init_zero_keepalive sourceOffset:0
                         sourceBytesPerRow:static_cast<NSUInteger>(nx) * 8u
                       sourceBytesPerImage:static_cast<NSUInteger>(nx) * ny * 8u
                                sourceSize:MTLSizeMake(nx, ny, nz)
                                 toTexture:init_list[ti] destinationSlice:0 destinationLevel:0
                         destinationOrigin:MTLOriginMake(0, 0, 0)];
                    }
                    [be endEncoding];
                }
            }

            GpuFluidStepParams fp = step;
            fp.dims[0] = nx; fp.dims[1] = ny; fp.dims[2] = nz; fp.dims[3] = jiters;
            MTLSize grid = MTLSizeMake(nx, ny, nz);
            MTLSize tg = MTLSizeMake(4, 4, 4);
            MTLSize groups = MTLSizeMake((nx + 3u) / 4u, (ny + 3u) / 4u, (nz + 3u) / 4u);

            // Single compute encoder for all 5 Eulerian Navier-Stokes stages (zero encoder churn!)
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            // 1. Inject + Buoyancy + Curl
            [ce setComputePipelineState:fluid3d_inject_pso_];
            [ce setBytes:&fp length:sizeof(fp) atIndex:0];
            [ce setTexture:fluid_vel_tex_[0] atIndex:0];
            [ce setTexture:fluid_scalar_tex_[0] atIndex:1];
            [ce setTexture:fluid_vel_tex_[1] atIndex:2];
            [ce setTexture:fluid_scalar_tex_[1] atIndex:3];
            [ce setTexture:fluid_curl_tex_ atIndex:4];
            [ce dispatchThreads:grid threadsPerThreadgroup:tg];
            [ce memoryBarrierWithScope:MTLBarrierScopeTextures];

            // 2. Vorticity Confinement + Semi-Lagrangian Advection
            [ce setComputePipelineState:fluid3d_advect_pso_];
            [ce setBytes:&fp length:sizeof(fp) atIndex:0];
            [ce setTexture:fluid_vel_tex_[1] atIndex:0];
            [ce setTexture:fluid_scalar_tex_[1] atIndex:1];
            [ce setTexture:fluid_curl_tex_ atIndex:2];
            [ce setTexture:fluid_vel_tex_[0] atIndex:3];
            [ce setTexture:fluid_scalar_tex_[0] atIndex:4];
            [ce setSamplerState:clamp_linear_sampler_ atIndex:0];
            [ce dispatchThreads:grid threadsPerThreadgroup:tg];
            [ce memoryBarrierWithScope:MTLBarrierScopeTextures];

            // 3. Divergence + Zero Pressure Init
            [ce setComputePipelineState:fluid3d_div_pso_];
            [ce setBytes:&fp length:sizeof(fp) atIndex:0];
            [ce setTexture:fluid_vel_tex_[0] atIndex:0];
            [ce setTexture:fluid_div_tex_ atIndex:1];
            [ce setTexture:fluid_press_tex_[0] atIndex:2];
            [ce dispatchThreads:grid threadsPerThreadgroup:tg];
            [ce memoryBarrierWithScope:MTLBarrierScopeTextures];

            // 4. Shared-Memory 4x4x4 Jacobi Pressure Poisson Solver (jiters ping-pong passes)
            uint32_t p_src = 0u;
            [ce setComputePipelineState:fluid3d_jacobi_pso_];
            [ce setBytes:&fp length:sizeof(fp) atIndex:0];
            [ce setTexture:fluid_div_tex_ atIndex:1];
            for (uint32_t it = 0u; it < jiters; ++it) {
                uint32_t p_dst = 1u - p_src;
                [ce setTexture:fluid_press_tex_[p_src] atIndex:0];
                [ce setTexture:fluid_press_tex_[p_dst] atIndex:2];
                [ce dispatchThreadgroups:groups threadsPerThreadgroup:tg];
                [ce memoryBarrierWithScope:MTLBarrierScopeTextures];
                p_src = p_dst;
            }

            // 5. Pressure Projection
            [ce setComputePipelineState:fluid3d_project_pso_];
            [ce setBytes:&fp length:sizeof(fp) atIndex:0];
            [ce setTexture:fluid_vel_tex_[0] atIndex:0];
            [ce setTexture:fluid_press_tex_[p_src] atIndex:1];
            [ce setTexture:fluid_vel_tex_[1] atIndex:2];
            [ce dispatchThreads:grid threadsPerThreadgroup:tg];
            [ce endEncoding];

            if (init_zero_keepalive) {
                id<MTLBuffer> cap_z = init_zero_keepalive;
                [cb addCompletedHandler:^(id<MTLCommandBuffer>) { (void)cap_z; }];
            }
            // Issue #68: Commit asynchronously (ZERO CPU stall; Metal queue orders before RenderFrameAAA!)
            [cb commit];
            std::swap(fluid_vel_tex_[0], fluid_vel_tex_[1]);
            fluid_vol_tex_ = fluid_scalar_tex_[0];
            return true;
        }
    }

    // Issue #68: Persistent Ocean FFT buffers + single compute encoder running 4 dispatches (threadgroup shared-memory 1D FFT)
    bool StepOceanFftGpu(const GpuOceanFftParams& params,
                         std::vector<float>& out_height_foam_rgba) override {
        if (!initialized_ || !device_ || !queue_ ||
            !ocean_fft_spec_pso_ || (!ocean_fft_tg_1d_pso_ && !ocean_fft_pass_pso_) || !ocean_fft_final_pso_) return false;
        uint32_t N = params.grid_size;
        if (N < 8u || (N & (N - 1u)) != 0u || N > 256u) return false;
        uint32_t stages = 0u;
        for (uint32_t tmp = N; tmp > 1u; tmp >>= 1u) ++stages;
        @autoreleasepool {
            const size_t cplx_bytes = static_cast<size_t>(N) * N * 2u * sizeof(float);
            const size_t out_floats = static_cast<size_t>(N) * N * 4u;
            if (ocean_fft_alloc_n_ != N || !ocean_fft_h_buf_[0] || !ocean_fft_out_buf_) {
                for (int b = 0; b < 2; ++b) {
                    ocean_fft_h_buf_[b]  = [device_ newBufferWithLength:cplx_bytes options:MTLResourceStorageModePrivate];
                    ocean_fft_dx_buf_[b] = [device_ newBufferWithLength:cplx_bytes options:MTLResourceStorageModePrivate];
                    ocean_fft_dy_buf_[b] = [device_ newBufferWithLength:cplx_bytes options:MTLResourceStorageModePrivate];
                }
                ocean_fft_out_buf_ = [device_ newBufferWithLength:out_floats * sizeof(float) options:MTLResourceStorageModeShared];
                ocean_fft_alloc_n_ = N;
            }
            if (!ocean_fft_h_buf_[0] || !ocean_fft_h_buf_[1] || !ocean_fft_dx_buf_[0] ||
                !ocean_fft_dy_buf_[0] || !ocean_fft_out_buf_) return false;

            MTLSize grid = MTLSizeMake(N, N, 1);
            MTLSize tg = MTLSizeMake(std::min<NSUInteger>(16, N), std::min<NSUInteger>(16, N), 1);
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];

            // 1. Phillips spectrum synthesis -> ping-pong slot 0
            [ce setComputePipelineState:ocean_fft_spec_pso_];
            [ce setBytes:&params length:sizeof(params) atIndex:0];
            [ce setBuffer:ocean_fft_h_buf_[0] offset:0 atIndex:1];
            [ce setBuffer:ocean_fft_dx_buf_[0] offset:0 atIndex:2];
            [ce setBuffer:ocean_fft_dy_buf_[0] offset:0 atIndex:3];
            [ce dispatchThreads:grid threadsPerThreadgroup:tg];
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2. Single-pass threadgroup shared-memory 1D FFT (horizontal + vertical = 2 dispatches total!)
            struct FftPassPush { uint32_t grid_size; uint32_t stage; uint32_t horizontal; uint32_t pad; };
            uint32_t cur = 0u;
            if (ocean_fft_tg_1d_pso_) {
                [ce setComputePipelineState:ocean_fft_tg_1d_pso_];
                for (uint32_t dir = 0u; dir < 2u; ++dir) {
                    const uint32_t nxt = 1u - cur;
                    FftPassPush pp{N, stages, (dir == 0u) ? 1u : 0u, 0u};
                    [ce setBytes:&pp length:sizeof(pp) atIndex:0];
                    [ce setBuffer:ocean_fft_h_buf_[cur] offset:0 atIndex:1];
                    [ce setBuffer:ocean_fft_dx_buf_[cur] offset:0 atIndex:2];
                    [ce setBuffer:ocean_fft_dy_buf_[cur] offset:0 atIndex:3];
                    [ce setBuffer:ocean_fft_h_buf_[nxt] offset:0 atIndex:4];
                    [ce setBuffer:ocean_fft_dx_buf_[nxt] offset:0 atIndex:5];
                    [ce setBuffer:ocean_fft_dy_buf_[nxt] offset:0 atIndex:6];
                    [ce dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(N, 1, 1)];
                    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    cur = nxt;
                }
            } else {
                [ce setComputePipelineState:ocean_fft_pass_pso_];
                for (uint32_t dir = 0u; dir < 2u; ++dir) {
                    const uint32_t horiz = (dir == 0u) ? 1u : 0u;
                    for (uint32_t st = 0u; st < stages; ++st) {
                        const uint32_t nxt = 1u - cur;
                        FftPassPush pp{N, st, horiz, 0u};
                        [ce setBytes:&pp length:sizeof(pp) atIndex:0];
                        [ce setBuffer:ocean_fft_h_buf_[cur] offset:0 atIndex:1];
                        [ce setBuffer:ocean_fft_dx_buf_[cur] offset:0 atIndex:2];
                        [ce setBuffer:ocean_fft_dy_buf_[cur] offset:0 atIndex:3];
                        [ce setBuffer:ocean_fft_h_buf_[nxt] offset:0 atIndex:4];
                        [ce setBuffer:ocean_fft_dx_buf_[nxt] offset:0 atIndex:5];
                        [ce setBuffer:ocean_fft_dy_buf_[nxt] offset:0 atIndex:6];
                        [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        cur = nxt;
                    }
                }
            }

            // 3. Finalize checkerboard sign + choppiness + Jacobian whitecap foam
            [ce setComputePipelineState:ocean_fft_final_pso_];
            [ce setBytes:&params length:sizeof(params) atIndex:0];
            [ce setBuffer:ocean_fft_h_buf_[cur] offset:0 atIndex:1];
            [ce setBuffer:ocean_fft_dx_buf_[cur] offset:0 atIndex:2];
            [ce setBuffer:ocean_fft_dy_buf_[cur] offset:0 atIndex:3];
            [ce setBuffer:ocean_fft_out_buf_ offset:0 atIndex:4];
            [ce dispatchThreads:grid threadsPerThreadgroup:tg];
            [ce endEncoding];

            [cb commit];
            [cb waitUntilCompleted];
            out_height_foam_rgba.resize(out_floats);
            std::memcpy(out_height_foam_rgba.data(), ocean_fft_out_buf_.contents, out_floats * sizeof(float));
            return true;
        }
    }

    // Issues #64/#67: Readback private RGBA16Float velocity texture (unpack .rg) via on-demand blit
    bool ReadbackVelocityBufferRG16F(std::vector<float>& out_rg, int& out_w, int& out_h) override {
        if (!initialized_) return false;
        @autoreleasepool {
            DrainInFlightFrames();
            if (!last_frame_ran_vel_pass_ || !object_vel_tex_) {
                out_w = render_w_;
                out_h = render_h_;
                out_rg.assign(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 2u, 0.0f);
                return true;
            }
            out_w = static_cast<int>(object_vel_tex_.width);
            out_h = static_cast<int>(object_vel_tex_.height);
            const size_t npix = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
            const NSUInteger bpr = static_cast<NSUInteger>(out_w) * 8u; // RGBA16Float = 8 bytes/pixel
            const size_t bytes = static_cast<size_t>(bpr) * static_cast<size_t>(out_h);
            id<MTLBuffer> staging = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!staging) return false;
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:object_vel_tex_ sourceSlice:0 sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(static_cast<NSUInteger>(out_w), static_cast<NSUInteger>(out_h), 1)
                         toBuffer:staging destinationOffset:0
           destinationBytesPerRow:bpr destinationBytesPerImage:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const uint16_t* raw = reinterpret_cast<const uint16_t*>([staging contents]);
            auto halfToFloat = [](uint16_t h) -> float {
                uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
                uint32_t e = (h >> 10) & 0x1Fu;
                uint32_t m = h & 0x03FFu;
                uint32_t f = 0u;
                if (e == 0u) {
                    if (m != 0u) {
                        int exp = -14;
                        while ((m & 0x0400u) == 0u) { m <<= 1; --exp; }
                        m &= 0x03FFu;
                        f = s | (static_cast<uint32_t>(exp + 127) << 23) | (m << 13);
                    } else {
                        f = s;
                    }
                } else if (e == 31u) {
                    f = s | 0x7F800000u | (m << 13);
                } else {
                    f = s | ((e + 112u) << 23) | (m << 13);
                }
                float res = 0.0f;
                std::memcpy(&res, &f, sizeof(float));
                return res;
            };
            out_rg.resize(npix * 2u);
            for (size_t i = 0; i < npix; ++i) {
                out_rg[i * 2u + 0u] = halfToFloat(raw[i * 4u + 0u]);
                out_rg[i * 2u + 1u] = halfToFloat(raw[i * 4u + 1u]);
            }
            return true;
        }
    }

    // Issue #118: On-demand pre-tonemap linear HDR color readback (RGBA16Float -> float4 RGBA)
    bool ReadbackHdrColorRGBA16F(std::vector<float>& out_rgba, int& out_w, int& out_h) override {
        if (!initialized_ || !device_ || !queue_ || !hdr_color_tex_) return false;
        @autoreleasepool {
            DrainInFlightFrames();
            out_w = static_cast<int>(hdr_color_tex_.width);
            out_h = static_cast<int>(hdr_color_tex_.height);
            const size_t npix = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
            const NSUInteger bpr = static_cast<NSUInteger>(out_w) * 8u; // RGBA16Float = 8 bytes/pixel
            const size_t bytes = static_cast<size_t>(bpr) * static_cast<size_t>(out_h);
            id<MTLBuffer> staging = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!staging) return false;
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:hdr_color_tex_ sourceSlice:0 sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(static_cast<NSUInteger>(out_w), static_cast<NSUInteger>(out_h), 1)
                         toBuffer:staging destinationOffset:0
           destinationBytesPerRow:bpr destinationBytesPerImage:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const uint16_t* raw = reinterpret_cast<const uint16_t*>([staging contents]);
            auto halfToFloat = [](uint16_t h) -> float {
                uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
                uint32_t e = (h >> 10) & 0x1Fu;
                uint32_t m = h & 0x03FFu;
                uint32_t f = 0u;
                if (e == 0u) {
                    if (m != 0u) {
                        int exp = -14;
                        while ((m & 0x0400u) == 0u) { m <<= 1; --exp; }
                        m &= 0x03FFu;
                        f = s | (static_cast<uint32_t>(exp + 127) << 23) | (m << 13);
                    } else {
                        f = s;
                    }
                } else if (e == 31u) {
                    f = s | 0x7F800000u | (m << 13);
                } else {
                    f = s | ((e + 112u) << 23) | (m << 13);
                }
                float res = 0.0f;
                std::memcpy(&res, &f, sizeof(float));
                return res;
            };
            out_rgba.resize(npix * 4u);
            for (size_t i = 0; i < npix; ++i) {
                out_rgba[i * 4u + 0u] = halfToFloat(raw[i * 4u + 0u]);
                out_rgba[i * 4u + 1u] = halfToFloat(raw[i * 4u + 1u]);
                out_rgba[i * 4u + 2u] = halfToFloat(raw[i * 4u + 2u]);
                out_rgba[i * 4u + 3u] = halfToFloat(raw[i * 4u + 3u]);
            }
            return true;
        }
    }

    // Issue #67: Readback private R32Uint actor pick ID texture via on-demand blit
    bool ReadbackActorPickIds(std::vector<uint32_t>& out_ids, int& out_w, int& out_h) override {
        if (!initialized_) return false;
        @autoreleasepool {
            DrainInFlightFrames();
            if (!last_frame_ran_vel_pass_ || !actor_id_tex_) {
                out_w = render_w_;
                out_h = render_h_;
                out_ids.assign(static_cast<size_t>(out_w) * static_cast<size_t>(out_h), 0u);
                return true;
            }
            out_w = static_cast<int>(actor_id_tex_.width);
            out_h = static_cast<int>(actor_id_tex_.height);
            const NSUInteger bpr = static_cast<NSUInteger>(out_w) * sizeof(uint32_t);
            const size_t bytes = static_cast<size_t>(bpr) * static_cast<size_t>(out_h);
            id<MTLBuffer> staging = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!staging) return false;
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:actor_id_tex_ sourceSlice:0 sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(static_cast<NSUInteger>(out_w), static_cast<NSUInteger>(out_h), 1)
                         toBuffer:staging destinationOffset:0
           destinationBytesPerRow:bpr destinationBytesPerImage:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            out_ids.resize(static_cast<size_t>(out_w) * static_cast<size_t>(out_h));
            std::memcpy(out_ids.data(), [staging contents], bytes);
            return true;
        }
    }

    // Issue #87: Readback private Depth32Float scene depth buffer (NDC depth in [0, 1]) via on-demand blit.
    bool SupportsSceneDepthReadback() const override {
        return initialized_ && depth_tex_ != nil;
    }

    bool ReadbackSceneDepthR32F(std::vector<float>& out_depth, int& out_w, int& out_h) override {
        if (!initialized_ || !depth_tex_ || !device_ || !queue_) return false;
        @autoreleasepool {
            DrainInFlightFrames();
            out_w = static_cast<int>(depth_tex_.width);
            out_h = static_cast<int>(depth_tex_.height);
            if (out_w <= 0 || out_h <= 0) return false;
            const NSUInteger bpr = static_cast<NSUInteger>(out_w) * sizeof(float);
            const size_t bytes = static_cast<size_t>(bpr) * static_cast<size_t>(out_h);
            id<MTLBuffer> staging = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!staging) return false;
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:depth_tex_
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(static_cast<NSUInteger>(out_w), static_cast<NSUInteger>(out_h), 1)
                         toBuffer:staging
                destinationOffset:0
           destinationBytesPerRow:bpr
         destinationBytesPerImage:bytes
                          options:MTLBlitOptionNone];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return false;
            out_depth.resize(static_cast<size_t>(out_w) * static_cast<size_t>(out_h));
            std::memcpy(out_depth.data(), [staging contents], bytes);
            return true;
        }
    }

    // Wave 7 Track 2 + Issue #73: 3D R16Float Hardware-Filtered Sparse Brick Atlas + O(1) World-Space Radiance Cache
    bool UploadSparseSdfAndRadianceCache(const FVioSparseSdfBrickGrid& sdf,
                                         const FVioRadianceCache& cache) override {
        if (!initialized_ || !device_) return false;
        @autoreleasepool {
            GpuSparseSdfHeader hdr{};
            const auto& bricks = sdf.Bricks();
            std::vector<uint32_t> brick_table(1u, 0xFFFFFFFFu);

            uint32_t atlas_w = 8u, atlas_h = 8u, atlas_d = 8u;
            std::vector<__fp16> atlas_fp16;

            if (sdf.IsBuilt() && !bricks.empty()) {
                int32_t min_bx = bricks[0].bx, max_bx = bricks[0].bx;
                int32_t min_by = bricks[0].by, max_by = bricks[0].by;
                int32_t min_bz = bricks[0].bz, max_bz = bricks[0].bz;
                for (const auto& b : bricks) {
                    min_bx = std::min(min_bx, b.bx); max_bx = std::max(max_bx, b.bx);
                    min_by = std::min(min_by, b.by); max_by = std::max(max_by, b.by);
                    min_bz = std::min(min_bz, b.bz); max_bz = std::max(max_bz, b.bz);
                }
                const uint32_t nxb = static_cast<uint32_t>(max_bx - min_bx + 1);
                const uint32_t nyb = static_cast<uint32_t>(max_by - min_by + 1);
                const uint32_t nzb = static_cast<uint32_t>(max_bz - min_bz + 1);
                const size_t tcnt = static_cast<size_t>(nxb) * nyb * nzb;
                brick_table.assign(tcnt, 0xFFFFFFFFu);

                constexpr uint32_t kCols = 16u;
                constexpr uint32_t kRows = 16u;
                const uint32_t slices = std::max<uint32_t>(1u, static_cast<uint32_t>((bricks.size() + (kCols * kRows) - 1u) / (kCols * kRows)));
                atlas_w = kCols * 8u; // 128
                atlas_h = kRows * 8u; // 128
                atlas_d = std::min<uint32_t>(slices * 8u, 2048u);
                const uint32_t max_bricks = (atlas_w / 8u) * (atlas_h / 8u) * (atlas_d / 8u);
                atlas_fp16.assign(static_cast<size_t>(atlas_w) * atlas_h * atlas_d, static_cast<__fp16>(1000.0f));

                const size_t usable_bricks = std::min<size_t>(bricks.size(), max_bricks);
                for (size_t i = 0; i < usable_bricks; ++i) {
                    const auto& b = bricks[i];
                    const size_t flat = (static_cast<size_t>(b.bz - min_bz) * nyb + static_cast<size_t>(b.by - min_by)) * nxb
                                      + static_cast<size_t>(b.bx - min_bx);
                    if (flat < tcnt) brick_table[flat] = static_cast<uint32_t>(i);
                    const uint32_t bx = static_cast<uint32_t>(i) % kCols;
                    const uint32_t by = (static_cast<uint32_t>(i) / kCols) % kRows;
                    const uint32_t bz = static_cast<uint32_t>(i) / (kCols * kRows);
                    for (uint32_t lz = 0u; lz < 8u; ++lz) {
                        const size_t z_off = static_cast<size_t>(bz * 8u + lz) * atlas_w * atlas_h;
                        for (uint32_t ly = 0u; ly < 8u; ++ly) {
                            const size_t y_off = z_off + static_cast<size_t>(by * 8u + ly) * atlas_w + static_cast<size_t>(bx * 8u);
                            const size_t src_row = static_cast<size_t>(lz * 64u + ly * 8u);
                            for (uint32_t lx = 0u; lx < 8u; ++lx) {
                                atlas_fp16[y_off + lx] = static_cast<__fp16>(b.sdf[src_row + lx]);
                            }
                        }
                    }
                }
                const float vsz = std::max(sdf.VoxelSizeCm(), 1.0f);
                hdr.grid_min_voxel[0] = static_cast<float>(min_bx) * 8.0f * vsz;
                hdr.grid_min_voxel[1] = static_cast<float>(min_by) * 8.0f * vsz;
                hdr.grid_min_voxel[2] = static_cast<float>(min_bz) * 8.0f * vsz;
                hdr.grid_min_voxel[3] = vsz;
                hdr.brick_min_cnt[0] = min_bx;
                hdr.brick_min_cnt[1] = min_by;
                hdr.brick_min_cnt[2] = min_bz;
                hdr.brick_min_cnt[3] = static_cast<int32_t>(usable_bricks);
                hdr.brick_grid_dims[0] = nxb;
                hdr.brick_grid_dims[1] = nyb;
                hdr.brick_grid_dims[2] = nzb;
                hdr.brick_grid_dims[3] = 1u;
            } else {
                atlas_fp16.assign(static_cast<size_t>(atlas_w) * atlas_h * atlas_d, static_cast<__fp16>(1000.0f));
            }

            // Allocate/update 3D R16Float hardware-filtered brick atlas texture (async staging blit)
            if (!sparse_brick_atlas_tex_ ||
                sparse_brick_atlas_tex_.width != atlas_w ||
                sparse_brick_atlas_tex_.height != atlas_h ||
                sparse_brick_atlas_tex_.depth != atlas_d) {
                MTLTextureDescriptor* atd = [[MTLTextureDescriptor alloc] init];
                atd.textureType = MTLTextureType3D;
                atd.pixelFormat = MTLPixelFormatR16Float;
                atd.width = atlas_w;
                atd.height = atlas_h;
                atd.depth = atlas_d;
                atd.mipmapLevelCount = 1;
                atd.usage = MTLTextureUsageShaderRead;
                atd.storageMode = MTLStorageModePrivate;
                sparse_brick_atlas_tex_ = [device_ newTextureWithDescriptor:atd];
            }
            if (sparse_brick_atlas_tex_) {
                const size_t abytes = atlas_fp16.size() * sizeof(__fp16);
                id<MTLBuffer> staging = [device_ newBufferWithBytes:atlas_fp16.data() length:abytes options:MTLResourceStorageModeShared];
                if (staging) {
                    const NSUInteger bpr = static_cast<NSUInteger>(atlas_w) * sizeof(__fp16);
                    const NSUInteger bpi = bpr * static_cast<NSUInteger>(atlas_h);
                    id<MTLBlitCommandEncoder> blit = EnsurePendingUploadBlit(abytes);
                    if (blit) {
                        [blit copyFromBuffer:staging sourceOffset:0
                           sourceBytesPerRow:bpr sourceBytesPerImage:bpi
                                  sourceSize:MTLSizeMake(atlas_w, atlas_h, atlas_d)
                                   toTexture:sparse_brick_atlas_tex_ destinationSlice:0 destinationLevel:0
                           destinationOrigin:MTLOriginMake(0, 0, 0)];
                        TrackPendingStagingBuffer(staging, abytes);
                    }
                }
            }

            const auto& probes = cache.Probes();
            std::vector<GpuRadianceProbe> gpu_probes;
            gpu_probes.reserve(std::max<size_t>(1u, probes.size()));
            for (const auto& p : probes) {
                GpuRadianceProbe gp{};
                gp.pos_conf[0] = static_cast<float>(p.position.X);
                gp.pos_conf[1] = static_cast<float>(p.position.Y);
                gp.pos_conf[2] = static_cast<float>(p.position.Z);
                gp.pos_conf[3] = std::max(p.confidence, 0.25f);
                gp.normal_oct[0] = static_cast<float>(p.surface_normal.X);
                gp.normal_oct[1] = static_cast<float>(p.surface_normal.Y);
                gp.normal_oct[2] = static_cast<float>(p.surface_normal.Z);
                gp.normal_oct[3] = 0.0f;
                gp.sh_l0[0] = p.sh_l0.R;
                gp.sh_l0[1] = p.sh_l0.G;
                gp.sh_l0[2] = p.sh_l0.B;
                gp.sh_l0[3] = 1.0f;
                gp.sh_l1_dir[0] = (p.sh_l1[0].R + p.sh_l1[1].R + p.sh_l1[2].R) * 0.3333f;
                gp.sh_l1_dir[1] = (p.sh_l1[0].G + p.sh_l1[1].G + p.sh_l1[2].G) * 0.3333f;
                gp.sh_l1_dir[2] = (p.sh_l1[0].B + p.sh_l1[1].B + p.sh_l1[2].B) * 0.3333f;
                gp.sh_l1_dir[3] = 0.0f;
                gpu_probes.push_back(gp);
            }
            constexpr uint32_t kHashSize = 2048u;
            constexpr uint32_t kHashMask = kHashSize - 1u;
            const float cell_cm = std::max(cache.CellSizeCm(), 10.0f);
            std::vector<GpuProbeHashCell> hash_cells(kHashSize);
            std::vector<GpuRadianceProbe> sorted_probes;
            if (!probes.empty()) {
                std::vector<std::vector<uint32_t>> buckets(kHashSize);
                for (uint32_t i = 0u; i < static_cast<uint32_t>(gpu_probes.size()); ++i) {
                    const auto& gp = gpu_probes[i];
                    int32_t cx = static_cast<int32_t>(std::floor(gp.pos_conf[0] / cell_cm));
                    int32_t cy = static_cast<int32_t>(std::floor(gp.pos_conf[1] / cell_cm));
                    int32_t cz = static_cast<int32_t>(std::floor(gp.pos_conf[2] / cell_cm));
                    uint32_t slot = HashProbeCell3D(cx, cy, cz, kHashMask);
                    buckets[slot].push_back(i);
                }
                sorted_probes.reserve(gpu_probes.size());
                for (uint32_t s = 0u; s < kHashSize; ++s) {
                    hash_cells[s].start = static_cast<uint32_t>(sorted_probes.size());
                    hash_cells[s].count = static_cast<uint32_t>(buckets[s].size());
                    for (uint32_t idx : buckets[s]) {
                        sorted_probes.push_back(gpu_probes[idx]);
                    }
                }
            }
            if (sorted_probes.empty()) sorted_probes.push_back(GpuRadianceProbe{});
            hdr.probe_params[0] = cell_cm;
            hdr.probe_params[1] = static_cast<float>(probes.size());
            hdr.probe_params[2] = probes.empty() ? 0.0f : static_cast<float>(kHashMask);
            hdr.probe_params[3] = probes.empty() ? 0.0f : 1.0f;

            sparse_brick_table_buf_ = MakeGpuBuffer(brick_table.data(), brick_table.size() * sizeof(uint32_t));
            sparse_probes_buf_      = MakeGpuBuffer(sorted_probes.data(), sorted_probes.size() * sizeof(GpuRadianceProbe));
            sparse_probe_hash_buf_  = MakeGpuBuffer(hash_cells.data(), hash_cells.size() * sizeof(GpuProbeHashCell));
            sparse_sdf_hdr_ = hdr;
            return sparse_brick_table_buf_ != nil && sparse_brick_atlas_tex_ != nil &&
                   sparse_probes_buf_ != nil && sparse_probe_hash_buf_ != nil;
        }
    }

    // Wave 7/8 Track 3: Visibility Buffer Controls & Stats
    bool SupportsVisibilityBuffer() const override {
        return initialized_ && !is_paravirtual_ && supports_metal3_ &&
               visbuf_build_tasks_pso_ != nil && visbuf_clear_pso_ != nil &&
               visbuf_sw_raster_pso_ != nil && visbuf_shade_pso_ != nil && visbuf_hw_pso_ != nil;
    }
    void SetVisibilityBufferEnabled(bool enabled) override { visbuf_enabled_ = enabled; }
    bool IsVisibilityBufferEnabled() const override { return visbuf_enabled_; }
    void SetVisBufTileClassificationEnabled(bool enabled) override { visbuf_tile_classify_enabled_ = enabled; }
    bool IsVisBufTileClassificationEnabled() const override { return visbuf_tile_classify_enabled_; }
    void SetVisBufDepthResolveEnabled(bool enabled) override { visbuf_depth_resolve_enabled_ = enabled; }
    bool IsVisBufDepthResolveEnabled() const override { return visbuf_depth_resolve_enabled_; }
    GpuVisBufStats LastVisBufStats() const override {
        EnsureLatestSynced();
        std::lock_guard<std::mutex> lk(stats_mutex_);
        return last_visbuf_stats_;
    }

    bool SupportsGpuClothAndHair() const override {
        return initialized_ && cloth_predict_pso_ != nil && cloth_solve_pso_ != nil &&
               cloth_apply_pso_ != nil && groom_hair_sim_pso_ != nil;
    }

    // Wave 7 Track 5 + Issue #68: Single-encoder GPU Compute XPBD Cloth Solver
    bool StepClothXpbdGpu(const GpuClothStepParams& params,
                          const std::vector<GpuClothConstraint>& constraints,
                          std::vector<GpuClothParticle>& io_particles) override {
        if (!initialized_ || !device_ || !queue_ || !cloth_predict_pso_ || !cloth_solve_pso_ || !cloth_apply_pso_ ||
            io_particles.empty()) {
            return false;
        }
        @autoreleasepool {
            const uint32_t np = static_cast<uint32_t>(io_particles.size());
            const uint32_t nc = static_cast<uint32_t>(constraints.size());
            const uint32_t iters = std::clamp(params.counts[2], 1u, 16u);
            GpuClothStepParams cp = params;
            cp.counts[0] = np;
            cp.counts[1] = nc;
            cp.counts[2] = iters;

            const size_t pbytes = static_cast<size_t>(np) * sizeof(GpuClothParticle);
            const size_t cbytes = std::max<size_t>(1u, nc) * sizeof(GpuClothConstraint);
            const size_t abytes = static_cast<size_t>(np) * 4u * sizeof(int32_t);
            if (!cloth_particles_buf_ || cloth_particles_buf_.length < pbytes) {
                cloth_particles_buf_ = [device_ newBufferWithLength:pbytes options:MTLResourceStorageModeShared];
            }
            if (!cloth_constraints_buf_ || cloth_constraints_buf_.length < cbytes) {
                cloth_constraints_buf_ = [device_ newBufferWithLength:cbytes options:MTLResourceStorageModeShared];
            }
            if (!cloth_corr_buf_ || cloth_corr_buf_.length < abytes) {
                cloth_corr_buf_ = [device_ newBufferWithLength:abytes options:MTLResourceStorageModePrivate];
            }
            if (!cloth_particles_buf_ || !cloth_constraints_buf_ || !cloth_corr_buf_) return false;

            std::memcpy([cloth_particles_buf_ contents], io_particles.data(), pbytes);
            if (nc > 0u) std::memcpy([cloth_constraints_buf_ contents], constraints.data(), nc * sizeof(GpuClothConstraint));

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:cloth_predict_pso_];
            [ce setBytes:&cp length:sizeof(cp) atIndex:0];
            [ce setBuffer:cloth_particles_buf_ offset:0 atIndex:1];
            [ce setBuffer:cloth_corr_buf_ offset:0 atIndex:2];
            [ce dispatchThreads:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, np), 1, 1)];
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

            for (uint32_t it = 0u; it < iters; ++it) {
                if (nc > 0u) {
                    [ce setComputePipelineState:cloth_solve_pso_];
                    [ce setBytes:&cp length:sizeof(cp) atIndex:0];
                    [ce setBuffer:cloth_particles_buf_ offset:0 atIndex:1];
                    [ce setBuffer:cloth_constraints_buf_ offset:0 atIndex:2];
                    [ce setBuffer:cloth_corr_buf_ offset:0 atIndex:3];
                    [ce dispatchThreads:MTLSizeMake(nc, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, nc), 1, 1)];
                    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [ce setComputePipelineState:cloth_apply_pso_];
                [ce setBytes:&cp length:sizeof(cp) atIndex:0];
                [ce setBuffer:cloth_particles_buf_ offset:0 atIndex:1];
                [ce setBuffer:cloth_corr_buf_ offset:0 atIndex:2];
                [ce dispatchThreads:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, np), 1, 1)];
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::memcpy(io_particles.data(), [cloth_particles_buf_ contents], pbytes);
            return true;
        }
    }

    bool StepGroomHairGpu(const GpuHairStepParams& params,
                          const std::vector<GpuHairPoint>& rest_points,
                          std::vector<GpuHairPoint>& io_points) override {
        if (!initialized_ || !device_ || !queue_ || !groom_hair_sim_pso_ ||
            params.counts[0] == 0u || params.counts[1] < 2u) {
            return false;
        }
        const size_t expected = static_cast<size_t>(params.counts[0]) * static_cast<size_t>(params.counts[1]);
        if (rest_points.size() < expected || io_points.size() < expected) return false;
        @autoreleasepool {
            const size_t bytes = expected * sizeof(GpuHairPoint);
            if (!hair_rest_buf_ || hair_rest_buf_.length < bytes) {
                hair_rest_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            }
            if (!hair_points_buf_ || hair_points_buf_.length < bytes) {
                hair_points_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            }
            if (!hair_rest_buf_ || !hair_points_buf_) return false;
            std::memcpy([hair_rest_buf_ contents], rest_points.data(), bytes);
            std::memcpy([hair_points_buf_ contents], io_points.data(), bytes);

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:groom_hair_sim_pso_];
            [ce setBytes:&params length:sizeof(params) atIndex:0];
            [ce setBuffer:hair_rest_buf_ offset:0 atIndex:1];
            [ce setBuffer:hair_points_buf_ offset:0 atIndex:2];
            [ce dispatchThreads:MTLSizeMake(params.counts[0], 1, 1)
          threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, params.counts[0]), 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::memcpy(io_points.data(), [hair_points_buf_ contents], bytes);
            return true;
        }
    }

    // Issue #136: Resident, batched, asynchronous GPU compute solver for all world cloth & groom components.
    // Encodes all objects in one compute command buffer without blocking CPU wait; completion handler records GPU solver cost.
    bool StepClothAndGroomBatchResidentGpu(const std::vector<GpuResidentClothStepItem>& cloths,
                                           const std::vector<GpuResidentGroomStepItem>& grooms) override {
        if (!initialized_ || !device_ || !queue_ || !cloth_predict_pso_ || !cloth_solve_pso_ ||
            !cloth_apply_pso_ || !groom_hair_sim_pso_) {
            return false;
        }
        if (cloths.empty() && grooms.empty()) return true;
        @autoreleasepool {
            uint64_t uploaded_bytes = 0u;
            bool need_upload_sync = false;
            for (const auto& item : cloths) {
                if (item.particle_count == 0u) continue;
                auto it = resident_cloths_.find(item.object_id);
                if (it != resident_cloths_.end() &&
                    (it->second.cpu_rev != item.cpu_state_revision || it->second.np != item.particle_count || it->second.nc != item.constraint_count)) {
                    need_upload_sync = true;
                    break;
                }
            }
            if (!need_upload_sync) {
                for (const auto& item : grooms) {
                    if (item.total_points < 2u) continue;
                    auto it = resident_grooms_.find(item.object_id);
                    if (it != resident_grooms_.end() &&
                        (it->second.cpu_rev != item.cpu_state_revision || it->second.total_points != item.total_points)) {
                        need_upload_sync = true;
                        break;
                    }
                }
            }
            if (need_upload_sync && last_sim_cb_ && last_sim_cb_.status < MTLCommandBufferStatusCompleted) {
                const double tw0 = FPlatformTime::Seconds();
                [last_sim_cb_ waitUntilCompleted];
                const double tw_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
                std::lock_guard<std::mutex> lk(sim_diag_mutex_);
                sim_diag_.total_cpu_wait_ms += tw_ms;
                sim_diag_.last_cpu_wait_ms = tw_ms;
            }

            struct ReadyClothBatch {
                ResidentClothGpu* entry;
                GpuClothStepParams params;
                uint32_t np;
                uint32_t nc;
                uint32_t iters;
            };
            struct ReadyGroomBatch {
                ResidentGroomGpu* entry;
                GpuHairStepParams params;
                uint32_t nstrands;
            };
            std::vector<ReadyClothBatch> ready_c;
            ready_c.reserve(cloths.size());
            std::vector<ReadyGroomBatch> ready_g;
            ready_g.reserve(grooms.size());

            for (const auto& item : cloths) {
                if (item.particle_count == 0u) continue;
                auto& e = resident_cloths_[item.object_id];
                const uint32_t np = item.particle_count;
                const uint32_t nc = item.constraint_count;
                const size_t pbytes = static_cast<size_t>(np) * sizeof(GpuClothParticle);
                const size_t cbytes = std::max<size_t>(1u, nc) * sizeof(GpuClothConstraint);
                const size_t abytes = static_cast<size_t>(np) * 4u * sizeof(int32_t);
                const bool need_alloc = (!e.particles || e.particles.length < pbytes ||
                                         !e.constraints || e.constraints.length < cbytes ||
                                         !e.corr || e.corr.length < abytes);
                if (need_alloc) {
                    allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, e.gpu_bytes);
                    e.particles = [device_ newBufferWithLength:pbytes options:MTLResourceStorageModeShared];
                    e.constraints = [device_ newBufferWithLength:cbytes options:MTLResourceStorageModeShared];
                    e.corr = [device_ newBufferWithLength:abytes options:MTLResourceStorageModePrivate];
                    e.gpu_bytes = static_cast<uint64_t>(pbytes + cbytes + abytes);
                    allocated_gpu_bytes_ += e.gpu_bytes;
                    e.cpu_rev = 0u;
                }
                if (!e.particles || !e.constraints || !e.corr) continue;
                if (e.cpu_rev != item.cpu_state_revision || e.np != np || e.nc != nc) {
                    if (item.initial_particles) {
                        std::memcpy([e.particles contents], item.initial_particles, pbytes);
                        uploaded_bytes += static_cast<uint64_t>(pbytes);
                    }
                    if (nc > 0u && item.constraints) {
                        std::memcpy([e.constraints contents], item.constraints, nc * sizeof(GpuClothConstraint));
                        uploaded_bytes += static_cast<uint64_t>(nc * sizeof(GpuClothConstraint));
                    }
                    e.np = np;
                    e.nc = nc;
                    e.cpu_rev = item.cpu_state_revision;
                }
                GpuClothStepParams cp = item.params;
                cp.counts[0] = np;
                cp.counts[1] = nc;
                const uint32_t iters = std::clamp(cp.counts[2], 1u, 16u);
                cp.counts[2] = iters;
                ready_c.push_back({&e, cp, np, nc, iters});
            }

            for (const auto& item : grooms) {
                if (item.total_points < 2u || item.params.counts[0] == 0u || item.params.counts[1] < 2u) continue;
                auto& e = resident_grooms_[item.object_id];
                const size_t bytes = static_cast<size_t>(item.total_points) * sizeof(GpuHairPoint);
                const bool need_alloc = (!e.rest_pts || e.rest_pts.length < bytes ||
                                         !e.cur_pts || e.cur_pts.length < bytes);
                if (need_alloc) {
                    allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, e.gpu_bytes);
                    e.rest_pts = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                    e.cur_pts = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                    e.gpu_bytes = static_cast<uint64_t>(bytes * 2u);
                    allocated_gpu_bytes_ += e.gpu_bytes;
                    e.cpu_rev = 0u;
                }
                if (!e.rest_pts || !e.cur_pts) continue;
                if (e.cpu_rev != item.cpu_state_revision || e.total_points != item.total_points) {
                    if (item.rest_points) {
                        std::memcpy([e.rest_pts contents], item.rest_points, bytes);
                        uploaded_bytes += static_cast<uint64_t>(bytes);
                    }
                    if (item.initial_points) {
                        std::memcpy([e.cur_pts contents], item.initial_points, bytes);
                        uploaded_bytes += static_cast<uint64_t>(bytes);
                    }
                    e.total_points = item.total_points;
                    e.cpu_rev = item.cpu_state_revision;
                }
                ready_g.push_back({&e, item.params, item.params.counts[0]});
            }

            if (ready_c.empty() && ready_g.empty()) return false;

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            for (const auto& rc : ready_c) {
                [ce setComputePipelineState:cloth_predict_pso_];
                [ce setBytes:&rc.params length:sizeof(rc.params) atIndex:0];
                [ce setBuffer:rc.entry->particles offset:0 atIndex:1];
                [ce setBuffer:rc.entry->corr offset:0 atIndex:2];
                [ce dispatchThreads:MTLSizeMake(rc.np, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, rc.np), 1, 1)];
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                for (uint32_t it = 0u; it < rc.iters; ++it) {
                    if (rc.nc > 0u) {
                        [ce setComputePipelineState:cloth_solve_pso_];
                        [ce setBytes:&rc.params length:sizeof(rc.params) atIndex:0];
                        [ce setBuffer:rc.entry->particles offset:0 atIndex:1];
                        [ce setBuffer:rc.entry->constraints offset:0 atIndex:2];
                        [ce setBuffer:rc.entry->corr offset:0 atIndex:3];
                        [ce dispatchThreads:MTLSizeMake(rc.nc, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, rc.nc), 1, 1)];
                        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [ce setComputePipelineState:cloth_apply_pso_];
                    [ce setBytes:&rc.params length:sizeof(rc.params) atIndex:0];
                    [ce setBuffer:rc.entry->particles offset:0 atIndex:1];
                    [ce setBuffer:rc.entry->corr offset:0 atIndex:2];
                    [ce dispatchThreads:MTLSizeMake(rc.np, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, rc.np), 1, 1)];
                    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            for (const auto& rg : ready_g) {
                [ce setComputePipelineState:groom_hair_sim_pso_];
                [ce setBytes:&rg.params length:sizeof(rg.params) atIndex:0];
                [ce setBuffer:rg.entry->rest_pts offset:0 atIndex:1];
                [ce setBuffer:rg.entry->cur_pts offset:0 atIndex:2];
                [ce dispatchThreads:MTLSizeMake(rg.nstrands, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, rg.nstrands), 1, 1)];
            }
            [ce endEncoding];

            auto diag_state = sim_diag_shared_;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> completedCb) {
                if (!diag_state) return;
                const double t0 = completedCb.GPUStartTime;
                const double t1 = completedCb.GPUEndTime;
                if (t1 >= t0 && t0 > 0.0) {
                    const double ms = (t1 - t0) * 1000.0;
                    std::lock_guard<std::mutex> lk(diag_state->mtx);
                    diag_state->total_solver_gpu_ms += ms;
                    diag_state->last_solver_gpu_ms = ms;
                }
            }];
            last_sim_cb_ = cb;
            [cb commit]; // Asynchronous: NO CPU waitUntilCompleted!

            uint64_t total_res_bytes = 0u;
            for (const auto& kv : resident_cloths_) total_res_bytes += kv.second.gpu_bytes;
            for (const auto& kv : resident_grooms_) total_res_bytes += kv.second.gpu_bytes;
            {
                std::lock_guard<std::mutex> lk(sim_diag_mutex_);
                sim_diag_.batched_dispatches += 1u;
                sim_diag_.cloth_steps += static_cast<uint64_t>(ready_c.size());
                sim_diag_.groom_steps += static_cast<uint64_t>(ready_g.size());
                sim_diag_.resident_cloth_count = static_cast<uint32_t>(resident_cloths_.size());
                sim_diag_.resident_groom_count = static_cast<uint32_t>(resident_grooms_.size());
                sim_diag_.resident_gpu_bytes = total_res_bytes;
                sim_diag_.total_bytes_uploaded += uploaded_bytes;
            }
            return true;
        }
    }

    bool ReadbackResidentClothGpu(const Uuid7& object_id,
                                  std::vector<GpuClothParticle>& out_particles) override {
        auto it = resident_cloths_.find(object_id);
        if (!initialized_ || it == resident_cloths_.end() || !it->second.particles || it->second.np == 0u) {
            out_particles.clear();
            return false;
        }
        @autoreleasepool {
            if (last_sim_cb_ && last_sim_cb_.status < MTLCommandBufferStatusCompleted) {
                const double tw0 = FPlatformTime::Seconds();
                [last_sim_cb_ waitUntilCompleted];
                const double tw_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
                std::lock_guard<std::mutex> lk(sim_diag_mutex_);
                sim_diag_.total_cpu_wait_ms += tw_ms;
                sim_diag_.last_cpu_wait_ms = tw_ms;
            }
            const size_t bytes = static_cast<size_t>(it->second.np) * sizeof(GpuClothParticle);
            out_particles.resize(it->second.np);
            std::memcpy(out_particles.data(), [it->second.particles contents], bytes);
            {
                std::lock_guard<std::mutex> lk(sim_diag_mutex_);
                sim_diag_.total_bytes_downloaded += static_cast<uint64_t>(bytes);
            }
            return true;
        }
    }

    bool ReadbackResidentGroomGpu(const Uuid7& object_id,
                                  std::vector<GpuHairPoint>& out_points) override {
        auto it = resident_grooms_.find(object_id);
        if (!initialized_ || it == resident_grooms_.end() || !it->second.cur_pts || it->second.total_points == 0u) {
            out_points.clear();
            return false;
        }
        @autoreleasepool {
            if (last_sim_cb_ && last_sim_cb_.status < MTLCommandBufferStatusCompleted) {
                const double tw0 = FPlatformTime::Seconds();
                [last_sim_cb_ waitUntilCompleted];
                const double tw_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
                std::lock_guard<std::mutex> lk(sim_diag_mutex_);
                sim_diag_.total_cpu_wait_ms += tw_ms;
                sim_diag_.last_cpu_wait_ms = tw_ms;
            }
            const size_t bytes = static_cast<size_t>(it->second.total_points) * sizeof(GpuHairPoint);
            out_points.resize(it->second.total_points);
            std::memcpy(out_points.data(), [it->second.cur_pts contents], bytes);
            {
                std::lock_guard<std::mutex> lk(sim_diag_mutex_);
                sim_diag_.total_bytes_downloaded += static_cast<uint64_t>(bytes);
            }
            return true;
        }
    }

    void ReleaseResidentClothGroomGpu(const Uuid7& object_id) override {
        auto cit = resident_cloths_.find(object_id);
        if (cit != resident_cloths_.end()) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, cit->second.gpu_bytes);
            resident_cloths_.erase(cit);
        }
        auto git = resident_grooms_.find(object_id);
        if (git != resident_grooms_.end()) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, git->second.gpu_bytes);
            resident_grooms_.erase(git);
        }
    }

    GpuClothHairSimDiagnostics GetGpuClothHairDiagnostics() const override {
        GpuClothHairSimDiagnostics out{};
        {
            std::lock_guard<std::mutex> lk(sim_diag_mutex_);
            out = sim_diag_;
        }
        if (sim_diag_shared_) {
            std::lock_guard<std::mutex> lk(sim_diag_shared_->mtx);
            out.total_solver_gpu_ms = sim_diag_shared_->total_solver_gpu_ms;
            out.last_solver_gpu_ms = sim_diag_shared_->last_solver_gpu_ms;
        }
        return out;
    }

    // Wave 7 Track 8: 2x2 Diagnostic G-Buffer Contact Sheet (safe when lazy object_vel_tex_ was skipped!)
    bool ReadbackGBufferContactSheetRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) override {
        if (!initialized_ || !device_ || !queue_ || !gbuffer_contact_sheet_pso_ ||
            !offscreen_color_ || !normal_rough_tex_ || !depth_tex_) {
            return false;
        }
        @autoreleasepool {
            DrainInFlightFrames();
            const int w = width_;
            const int h = height_;
            if (!contact_sheet_tex_ || static_cast<int>(contact_sheet_tex_.width) != w ||
                static_cast<int>(contact_sheet_tex_.height) != h) {
                MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                              width:static_cast<NSUInteger>(w)
                                                                                             height:static_cast<NSUInteger>(h)
                                                                                          mipmapped:NO];
                td.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModeShared;
                contact_sheet_tex_ = [device_ newTextureWithDescriptor:td];
            }
            if (!contact_sheet_tex_) return false;
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:gbuffer_contact_sheet_pso_];
            [ce setTexture:offscreen_color_ atIndex:0];
            [ce setTexture:normal_rough_tex_ atIndex:1];
            [ce setTexture:depth_tex_ atIndex:2];
            [ce setTexture:(last_frame_ran_vel_pass_ && object_vel_tex_ ? object_vel_tex_ : white_tex_) atIndex:3];
            [ce setTexture:contact_sheet_tex_ atIndex:4];
            [ce setSamplerState:clamp_linear_sampler_ atIndex:0];
            [ce dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(w), static_cast<NSUInteger>(h), 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            out_w = w;
            out_h = h;
            const size_t row_bytes = static_cast<size_t>(w) * 4u;
            out_rgba8.resize(row_bytes * static_cast<size_t>(h));
            [contact_sheet_tex_ getBytes:out_rgba8.data()
                             bytesPerRow:row_bytes
                              fromRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(w), static_cast<NSUInteger>(h))
                             mipmapLevel:0];
            return true;
        }
    }

    bool SupportsAsyncFrameCapture() const override {
        return initialized_ && device_ != nil && queue_ != nil;
    }

    bool ArmAsyncFrameCapture(uint64_t handle, uint64_t frame_id, uint64_t tick_id, uint32_t max_ring_slots) override {
        if (!initialized_ || !device_ || handle == 0u) return false;
        const uint32_t cap = std::clamp<uint32_t>(max_ring_slots, 1u, 16u);
        if (armed_capture_slot_idx_ >= 0) return false;

        uint32_t active_cnt = 0u;
        int free_idx = -1;
        const size_t est_bpr = (static_cast<size_t>(std::max(1, width_)) * 4u + 255u) & ~static_cast<size_t>(255u);
        const size_t est_bytes = est_bpr * static_cast<size_t>(std::max(1, height_));
        for (size_t i = 0; i < async_capture_slots_.size(); ++i) {
            const auto& s = async_capture_slots_[i];
            if (s.in_use) {
                if (s.handle == handle) return false;
                ++active_cnt;
            } else if (free_idx < 0 ||
                       (s.staging_buf && s.buf_bytes >= est_bytes &&
                        (!async_capture_slots_[static_cast<size_t>(free_idx)].staging_buf ||
                         async_capture_slots_[static_cast<size_t>(free_idx)].buf_bytes < est_bytes))) {
                free_idx = static_cast<int>(i);
            }
        }
        if (active_cnt >= cap) return false;

        if (free_idx < 0) {
            if (async_capture_slots_.size() >= cap) return false;
            free_idx = static_cast<int>(async_capture_slots_.size());
            async_capture_slots_.emplace_back();
        }

        auto& s = async_capture_slots_[static_cast<size_t>(free_idx)];
        s.in_use = true;
        s.armed = true;
        s.submitted = false;
        s.failed = false;
        s.handle = handle;
        s.frame_id = frame_id;
        s.tick_id = tick_id;
        s.width = 0;
        s.height = 0;
        s.bytes_per_row = 0u;
        s.cb = nil;
        armed_capture_slot_idx_ = free_idx;
        return true;
    }

    bool IsAsyncCaptureReady(uint64_t handle) const override {
        if (handle == 0u) return false;
        for (const auto& s : async_capture_slots_) {
            if (!s.in_use || s.handle != handle) continue;
            if (s.failed) return true;
            if (!s.submitted || !s.cb) return false;
            const MTLCommandBufferStatus st = s.cb.status;
            return st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError;
        }
        return false;
    }

    bool ResolveAsyncFrameCapture(uint64_t handle, bool wait_if_pending, GpuAsyncCaptureReadback& out) override {
        out = GpuAsyncCaptureReadback{};
        out.handle = handle;
        if (handle == 0u) return false;
        @autoreleasepool {
            for (size_t i = 0; i < async_capture_slots_.size(); ++i) {
                auto& s = async_capture_slots_[i];
                if (!s.in_use || s.handle != handle) continue;
                out.frame_id = s.frame_id;
                out.tick_id = s.tick_id;

                auto releaseSlot = [&]() {
                    if (armed_capture_slot_idx_ == static_cast<int>(i)) armed_capture_slot_idx_ = -1;
                    s.in_use = false;
                    s.armed = false;
                    s.submitted = false;
                    s.failed = false;
                    s.handle = 0u;
                    s.cb = nil;
                };

                if (s.failed) {
                    releaseSlot();
                    return false;
                }
                if (!s.submitted || !s.cb) {
                    return false;
                }
                MTLCommandBufferStatus st = s.cb.status;
                if (st != MTLCommandBufferStatusCompleted && st != MTLCommandBufferStatusError) {
                    if (!wait_if_pending) {
                        return false;
                    }
                    const double tw0 = FPlatformTime::Seconds();
                    [s.cb waitUntilCompleted];
                    out.wait_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
                    st = s.cb.status;
                }
                if (st != MTLCommandBufferStatusCompleted || !s.staging_buf || s.width <= 0 || s.height <= 0) {
                    releaseSlot();
                    return false;
                }

                const double tr0 = FPlatformTime::Seconds();
                const size_t dst_stride = static_cast<size_t>(s.width) * 4u;
                out.rgba8.resize(dst_stride * static_cast<size_t>(s.height));
                const auto* src = static_cast<const uint8_t*>([s.staging_buf contents]);
                ConvertBgraToRgbaRows(src, s.bytes_per_row, out.rgba8.data(), dst_stride, s.width, s.height);
                out.readback_ms = (FPlatformTime::Seconds() - tr0) * 1000.0;
                out.width = s.width;
                out.height = s.height;
                out.ok = true;
                releaseSlot();
                return true;
            }
            return false;
        }
    }

    void DiscardAsyncFrameCapture(uint64_t handle) override {
        if (handle == 0u) return;
        @autoreleasepool {
            for (size_t i = 0; i < async_capture_slots_.size(); ++i) {
                auto& s = async_capture_slots_[i];
                if (!s.in_use || s.handle != handle) continue;
                if (s.submitted && s.cb) {
                    const MTLCommandBufferStatus st = s.cb.status;
                    if (st != MTLCommandBufferStatusCompleted && st != MTLCommandBufferStatusError) {
                        [s.cb waitUntilCompleted];
                    }
                }
                if (armed_capture_slot_idx_ == static_cast<int>(i)) armed_capture_slot_idx_ = -1;
                s.in_use = false;
                s.armed = false;
                s.submitted = false;
                s.failed = false;
                s.handle = 0u;
                s.cb = nil;
                return;
            }
        }
    }

    void DiscardAllAsyncFrameCaptures() override {
        @autoreleasepool {
            for (auto& s : async_capture_slots_) {
                if (s.submitted && s.cb) {
                    const MTLCommandBufferStatus st = s.cb.status;
                    if (st != MTLCommandBufferStatusCompleted && st != MTLCommandBufferStatusError) {
                        [s.cb waitUntilCompleted];
                    }
                }
                if (s.buf_bytes > 0u && allocated_gpu_bytes_ >= s.buf_bytes) {
                    allocated_gpu_bytes_ -= s.buf_bytes;
                }
                s.staging_buf = nil;
                s.buf_bytes = 0u;
                s.cb = nil;
            }
            async_capture_slots_.clear();
            armed_capture_slot_idx_ = -1;
        }
    }

    bool ReadbackColorRGBA8Timed(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h,
                                 double& out_wait_ms, double& out_readback_ms) override {
        out_wait_ms = 0.0;
        out_readback_ms = 0.0;
        if (!initialized_ || !offscreen_color_) return false;
        @autoreleasepool {
            out_w = static_cast<int>(offscreen_color_.width);
            out_h = static_cast<int>(offscreen_color_.height);
            const size_t dst_row_bytes = static_cast<size_t>(out_w) * 4u;
            const size_t total_dst_bytes = dst_row_bytes * static_cast<size_t>(out_h);

            // Fast GPU-detiled linear blit into persistent shared buffer (eliminates slow 1-core CPU getBytes detiling!)
            if (device_ && queue_ && total_dst_bytes >= 65536u) {
                const size_t bpr = (dst_row_bytes + 255u) & ~static_cast<size_t>(255u);
                const size_t need_bytes = bpr * static_cast<size_t>(out_h);
                if (!sync_readback_buf_ || sync_readback_buf_bytes_ < need_bytes) {
                    if (sync_readback_buf_bytes_ > 0u && allocated_gpu_bytes_ >= sync_readback_buf_bytes_) {
                        allocated_gpu_bytes_ -= sync_readback_buf_bytes_;
                    }
                    sync_readback_buf_ = [device_ newBufferWithLength:need_bytes options:MTLResourceStorageModeShared];
                    sync_readback_buf_bytes_ = sync_readback_buf_ ? need_bytes : 0u;
                    allocated_gpu_bytes_ += sync_readback_buf_bytes_;
                }
                if (sync_readback_buf_) {
                    const double tw0 = FPlatformTime::Seconds();
                    id<MTLCommandBuffer> rbCb = [queue_ commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [rbCb blitCommandEncoder];
                    [blit copyFromTexture:offscreen_color_
                              sourceSlice:0
                              sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:MTLSizeMake(static_cast<NSUInteger>(out_w), static_cast<NSUInteger>(out_h), 1)
                                 toBuffer:sync_readback_buf_
                        destinationOffset:0
                   destinationBytesPerRow:bpr
                 destinationBytesPerImage:need_bytes];
                    [blit endEncoding];
                    [rbCb commit];
                    [rbCb waitUntilCompleted];
                    // Keep last_submitted_cb_ intact if its completion handler hasn't published completed_frame_seq_ yet
                    // so EnsureLatestSynced() / EnsureFrame0Synced() never miss in-flight stats/timings.
                    if (completed_frame_seq_.load(std::memory_order_acquire) >= submitted_frame_seq_) {
                        last_submitted_cb_ = nil;
                    }
                    out_wait_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
                    if (rbCb.status != MTLCommandBufferStatusCompleted) return false;

                    const double tr0 = FPlatformTime::Seconds();
                    out_rgba8.resize(total_dst_bytes);
                    const auto* src = static_cast<const uint8_t*>([sync_readback_buf_ contents]);
                    ConvertBgraToRgbaRows(src, bpr, out_rgba8.data(), dst_row_bytes, out_w, out_h);
                    out_readback_ms = (FPlatformTime::Seconds() - tr0) * 1000.0;
                    return true;
                }
            }

            const double tw0 = FPlatformTime::Seconds();
            if (last_submitted_cb_) {
                [last_submitted_cb_ waitUntilCompleted];
                if (completed_frame_seq_.load(std::memory_order_acquire) >= submitted_frame_seq_) {
                    last_submitted_cb_ = nil;
                }
            }
            out_wait_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;

            const double tr0 = FPlatformTime::Seconds();
            if (readback_bgra_scratch_.size() < total_dst_bytes) {
                readback_bgra_scratch_.resize(total_dst_bytes);
            }
            [offscreen_color_ getBytes:readback_bgra_scratch_.data()
                           bytesPerRow:dst_row_bytes
                            fromRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(out_w), static_cast<NSUInteger>(out_h))
                           mipmapLevel:0];
            out_rgba8.resize(total_dst_bytes);
            ConvertBgraToRgbaRows(readback_bgra_scratch_.data(), dst_row_bytes,
                                  out_rgba8.data(), dst_row_bytes, out_w, out_h);
            out_readback_ms = (FPlatformTime::Seconds() - tr0) * 1000.0;
            return true;
        }
    }

    bool ReadbackColorRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) override {
        double wait_ms = 0.0, readback_ms = 0.0;
        return ReadbackColorRGBA8Timed(out_rgba8, out_w, out_h, wait_ms, readback_ms);
    }

    bool SaveLastFramePNG(const std::string& file_path) override {
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        if (!ReadbackColorRGBA8(rgba, w, h)) return false;
        return SaveRGBA8ToPngFile(file_path, rgba.data(), w, h, 1);
    }

private:
    void ReapCompletedRtRefitCbs(bool wait_all) const {
        while (!pending_rt_refit_cbs_.empty()) {
            id<MTLCommandBuffer> cb = pending_rt_refit_cbs_.front();
            if (!cb) {
                pending_rt_refit_cbs_.pop_front();
                continue;
            }
            if (wait_all) {
                [cb waitUntilCompleted];
            }
            const MTLCommandBufferStatus st = cb.status;
            if (st == MTLCommandBufferStatusCompleted) {
                ++rt_refit_completed_cb_count_;
                pending_rt_refit_cbs_.pop_front();
            } else if (st == MTLCommandBufferStatusError) {
                ++rt_refit_error_cb_count_;
                pending_rt_refit_cbs_.pop_front();
            } else {
                break;
            }
        }
    }

    void DrainInFlightFrames() {
        FlushPendingUploads(true);
        ReapCompletedRtRefitCbs(true);
        if (last_async_cb_) {
            [last_async_cb_ waitUntilCompleted];
            last_async_cb_ = nil;
        }
        if (last_submitted_cb_) {
            [last_submitted_cb_ waitUntilCompleted];
            last_submitted_cb_ = nil;
        }
        for (auto& s : async_capture_slots_) {
            if (s.submitted && s.cb) {
                const MTLCommandBufferStatus st = s.cb.status;
                if (st != MTLCommandBufferStatusCompleted && st != MTLCommandBufferStatusError) {
                    [s.cb waitUntilCompleted];
                }
            }
        }
        if (in_flight_sem_) {
            for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
                dispatch_semaphore_wait(in_flight_sem_, DISPATCH_TIME_FOREVER);
            }
            for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
                dispatch_semaphore_signal(in_flight_sem_);
            }
        }
        deferred_release_textures_.clear();
    }

    // Waits ONLY on frame 0 (first submitted frame before any completion handler has fired) so steady-state stays 100% stall-free
    void EnsureFrame0Synced() const {
        if (completed_frame_seq_.load(std::memory_order_acquire) == 0u && submitted_frame_seq_ > 0u) {
            if (last_submitted_cb_) {
                [last_submitted_cb_ waitUntilCompleted];
            }
            std::unique_lock<std::mutex> lk(stats_mutex_);
            frame_complete_cv_.wait_for(lk, std::chrono::milliseconds(2000), [&]() {
                return completed_frame_seq_.load(std::memory_order_acquire) > 0u;
            });
        }
    }

    // Waits for the most recently submitted frame when a caller explicitly queries GPU atomic counters (tests/MCP diagnostics)
    void EnsureLatestSynced() const {
        if (completed_frame_seq_.load(std::memory_order_acquire) < submitted_frame_seq_ &&
            last_submitted_cb_) {
            [last_submitted_cb_ waitUntilCompleted];
        }
    }

    // Issue #73: Optional build-time precompiled ooo_metal.metallib loader + #69 simdAligned + Mesh PSO binary archive
    bool BuildCoreShaderPipelines(bool allow_precompiled = true) {
        library_ = nil;
        if (allow_precompiled) {
            std::string precompiled = FindPrecompiledMetalLibPath();
            if (!precompiled.empty()) {
                NSError* libErr = nil;
                NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:precompiled.c_str()]];
                library_ = [device_ newLibraryWithURL:url error:&libErr];
                if (library_) {
                    Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Display,
                                             "Loaded precompiled Metal shader library: " + precompiled);
                }
            }
        }
        if (!library_) {
            std::string shader_err;
            std::string src = LoadMetalShaderSource(&shader_err);
            if (src.empty()) {
                last_init_error_ = shader_err.empty()
                    ? "Could not load ooo_metal.metal shader source"
                    : shader_err;
                Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Error, last_init_error_);
                return false;
            }
            NSError* err = nil;
            library_ = CompileMslToMetalLibrary(device_, src, true, &err);
            if (!library_) {
                std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "unknown shader error";
                last_init_error_ = "Metal shader compile failed: " + msg;
                Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Error, last_init_error_);
                return false;
            }
        }

        auto makeComputePSO = [&](NSString* fnName, bool simdAligned = false) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [library_ newFunctionWithName:fnName];
            if (!fn) return nil;
            MTLComputePipelineDescriptor* cd = [[MTLComputePipelineDescriptor alloc] init];
            cd.computeFunction = fn;
            if (simdAligned) {
                cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            }
            if (@available(macOS 11.0, *)) {
                if (binary_archive_) cd.binaryArchives = @[binary_archive_];
            }
            NSError* cerr = nil;
            id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithDescriptor:cd
                                                                                     options:MTLPipelineOptionNone
                                                                                  reflection:nil
                                                                                       error:&cerr];
            if (!pso) {
                std::string msg = cerr ? std::string([[cerr localizedDescription] UTF8String]) : "nil pso";
                Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Warning,
                    std::string("Compute PSO creation failed for ") + [fnName UTF8String] + ": " + msg);
            }
            if (pso && binary_archive_) {
                if (@available(macOS 11.0, *)) {
                    NSError* addErr = nil;
                    if ([binary_archive_ addComputePipelineFunctionsWithDescriptor:cd error:&addErr]) {
                        binary_archive_dirty_ = true;
                    }
                }
            }
            return pso;
        };

        auto buildRenderPSO = [&](MTLRenderPipelineDescriptor* d) -> id<MTLRenderPipelineState> {
            if (@available(macOS 11.0, *)) {
                if (binary_archive_) d.binaryArchives = @[binary_archive_];
            }
            NSError* perr = nil;
            id<MTLRenderPipelineState> pso = [device_ newRenderPipelineStateWithDescriptor:d error:&perr];
            if (!pso) {
                std::string msg = perr ? std::string([[perr localizedDescription] UTF8String]) : "nil pso";
                std::string fn = d.fragmentFunction && d.fragmentFunction.name ? std::string([d.fragmentFunction.name UTF8String]) : "unknown";
                Telemetry::Get().EmitLog("LogOooMetal", LogSeverity::Warning,
                    "Render PSO creation failed for " + fn + ": " + msg);
            }
            if (pso && binary_archive_) {
                if (@available(macOS 11.0, *)) {
                    NSError* addErr = nil;
                    if ([binary_archive_ addRenderPipelineFunctionsWithDescriptor:d error:&addErr]) {
                        binary_archive_dirty_ = true;
                    }
                }
            }
            return pso;
        };

        skin_pso_ = makeComputePSO(@"skin_and_morph_kernel", false);
        if (!skin_pso_) return false;
        meshlet_cull_compact_pso_       = makeComputePSO(@"meshlet_cull_compact_kernel", true);
        auto_exposure_hist_pso_         = makeComputePSO(@"auto_exposure_histogram_kernel", true);
        auto_exposure_adapt_pso_        = makeComputePSO(@"auto_exposure_adapt_kernel", true);
        sdf_gi_probe_pso_               = makeComputePSO(@"sdf_gi_probe_trace_kernel", false);
        hiz_mip0_pso_                   = makeComputePSO(@"hiz_build_mip0_kernel", true);
        hiz_down_pso_                   = makeComputePSO(@"hiz_downsample_kernel", true);
        clustered_light_cull_pso_       = makeComputePSO(@"clustered_light_cull_kernel", true);
        indirect_cull_pso_              = makeComputePSO(@"indirect_draw_cull_kernel", true);
        indirect_encode_pbr_pso_        = makeComputePSO(@"indirect_encode_pbr_kernel", true);
        indirect_encode_pbr_phase2_pso_ = makeComputePSO(@"indirect_encode_pbr_phase2_kernel", true);
        rvt_feedback_pso_               = makeComputePSO(@"rvt_feedback_kernel", true);
        indirect_encode_arg_buf_        = nil;
        indirect_encode_arg_buf_phase2_ = nil;
        motion_vec_pso_                 = makeComputePSO(@"compute_motion_vectors_kernel", true);
        froxel_inject_pso_              = makeComputePSO(@"volumetric_fog_inject_kernel", true);
        froxel_integrate_pso_           = makeComputePSO(@"volumetric_fog_integrate_kernel", true);
        rt_trace_pso_                   = makeComputePSO(@"rt_shadows_reflections_gi_kernel", true);
        rt_multi_bounce_pso_            = makeComputePSO(@"rt_multi_bounce_gi_kernel", true);
        rt_diffuse_gi_pso_              = makeComputePSO(@"rt_diffuse_gi_kernel", true);
        rt_refl_ao_pso_                 = makeComputePSO(@"rt_refl_ao_kernel", true);
        rt_refl_ao_denoise_pso_         = makeComputePSO(@"rt_refl_ao_denoise_kernel", true);
        rt_soft_sun_shadow_pso_         = makeComputePSO(@"rt_soft_sun_shadow_kernel", true);
        rt_soft_sun_shadow_denoise_pso_ = makeComputePSO(@"rt_soft_sun_shadow_denoise_kernel", true);
        rt_restir_di_temporal_pso_      = makeComputePSO(@"rt_restir_di_temporal_kernel", true);
        rt_restir_di_spatial_shade_pso_ = makeComputePSO(@"rt_restir_di_spatial_shade_kernel", true);
        rt_restir_di_denoise_pso_       = makeComputePSO(@"rt_restir_di_denoise_kernel", true);
        rt_direct_resolve_pso_          = makeComputePSO(@"rt_direct_resolve_kernel", true);
        viogi_compute_pso_              = makeComputePSO(@"viogi_composite_kernel", true);
        viogi_rt_compute_pso_           = makeComputePSO(@"viogi_composite_rt_kernel", true);
        rt_restir_temporal_pso_         = makeComputePSO(@"rt_restir_temporal_kernel", true);
        rt_restir_spatial_pso_          = makeComputePSO(@"rt_restir_spatial_kernel", true);
        rt_svgf_temporal_pso_           = makeComputePSO(@"rt_svgf_temporal_kernel", true);
        rt_svgf_atrous_pso_             = makeComputePSO(@"rt_svgf_atrous_kernel", true);
        rt_copy_gbuf_pso_               = makeComputePSO(@"rt_copy_gbuffer_history_kernel", true);
        vsm_mark_pso_                   = makeComputePSO(@"vsm_mark_pages_kernel", true);
        particle_sim_pso_               = makeComputePSO(@"particle_sim_kernel", false);
        cloud_noise_3d_pso_             = makeComputePSO(@"cloud_noise_3d_kernel", true);
        ocean_wave_compute_pso_         = makeComputePSO(@"ocean_wave_compute_kernel", false);
        fluid3d_inject_pso_             = makeComputePSO(@"fluid3d_inject_buoyancy_curl_kernel", false);
        fluid3d_advect_pso_             = makeComputePSO(@"fluid3d_vorticity_advect_kernel", false);
        fluid3d_div_pso_                = makeComputePSO(@"fluid3d_divergence_kernel", false);
        fluid3d_jacobi_pso_             = makeComputePSO(@"fluid3d_jacobi_pressure_kernel", true);
        fluid3d_project_pso_            = makeComputePSO(@"fluid3d_project_kernel", false);
        ocean_fft_spec_pso_             = makeComputePSO(@"ocean_fft_spectrum_kernel", false);
        ocean_fft_tg_1d_pso_            = makeComputePSO(@"ocean_fft_tg_1d_kernel", false);
        ocean_fft_pass_pso_             = makeComputePSO(@"ocean_fft_radix2_pass_kernel", false);
        ocean_fft_final_pso_            = makeComputePSO(@"ocean_fft_finalize_kernel", false);
        brdf_lut_pso_                   = makeComputePSO(@"generate_brdf_lut_kernel", true);
        sky_trans_lut_pso_              = makeComputePSO(@"sky_transmittance_lut_kernel", true);
        sky_ms_lut_pso_                 = makeComputePSO(@"sky_multiscatter_lut_kernel", true);
        sky_aerial_lut_pso_             = makeComputePSO(@"sky_aerial_lut_kernel", true);
        sky_ibl_bake_pso_               = makeComputePSO(@"bake_sky_cubemap_mip0_kernel", true);
        sky_ibl_prefilter_pso_          = makeComputePSO(@"prefilter_ibl_cubemap_kernel", false);
        sparse_gi_gather_pso_           = makeComputePSO(@"sparse_gi_gather_kernel", true);
        sparse_gi_bilateral_pso_        = makeComputePSO(@"sparse_gi_bilateral_compose_kernel", true);
        visbuf_build_tasks_pso_         = makeComputePSO(@"visbuf_build_tasks_kernel", true);
        visbuf_clear_pso_               = makeComputePSO(@"visbuf_clear_kernel", true);
        visbuf_sw_raster_pso_           = makeComputePSO(@"visbuf_sw_raster_kernel", true);
        visbuf_classify_pso_            = makeComputePSO(@"visbuf_classify_tiles_kernel", true);
        visbuf_shade_pso_               = makeComputePSO(@"visbuf_shade_kernel", true);
        cloth_predict_pso_              = makeComputePSO(@"cloth_xpbd_predict_kernel", false);
        cloth_solve_pso_                = makeComputePSO(@"cloth_xpbd_solve_kernel", false);
        cloth_apply_pso_                = makeComputePSO(@"cloth_xpbd_apply_kernel", false);
        groom_hair_sim_pso_             = makeComputePSO(@"groom_hair_sim_kernel", false);
        gbuffer_contact_sheet_pso_      = makeComputePSO(@"gbuffer_contact_sheet_kernel", false);
        {
            MTLRenderPipelineDescriptor* vb = [[MTLRenderPipelineDescriptor alloc] init];
            vb.vertexFunction = [library_ newFunctionWithName:@"visbuf_hw_vs"];
            vb.fragmentFunction = [library_ newFunctionWithName:@"visbuf_hw_fs"];
            vb.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
            vb.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            vb.supportIndirectCommandBuffers = YES;
            visbuf_hw_pso_ = (vb.vertexFunction && vb.fragmentFunction) ? buildRenderPSO(vb) : nil;
        }
        {
            MTLRenderPipelineDescriptor* dr = [[MTLRenderPipelineDescriptor alloc] init];
            dr.vertexFunction = [library_ newFunctionWithName:@"visbuf_depth_resolve_vs"];
            dr.fragmentFunction = [library_ newFunctionWithName:@"visbuf_depth_resolve_fs"];
            dr.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            visbuf_depth_resolve_pso_ = (dr.vertexFunction && dr.fragmentFunction) ? buildRenderPSO(dr) : nil;
        }

        auto makeMRTPSO = [&](NSString* vsName, id<MTLFunction> fsFn, bool blend) -> id<MTLRenderPipelineState> {
            MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
            d.vertexFunction = [library_ newFunctionWithName:vsName];
            d.fragmentFunction = fsFn;
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
            d.colorAttachments[2].pixelFormat = MTLPixelFormatRG8Unorm;
            d.colorAttachments[3].pixelFormat = MTLPixelFormatRG11B10Float;
            if (blend) {
                d.colorAttachments[0].blendingEnabled = YES;
                d.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
                d.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
                d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
                d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
                d.colorAttachments[2].writeMask = MTLColorWriteMaskNone;
                d.colorAttachments[3].writeMask = MTLColorWriteMaskNone;
            }
            d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            return buildRenderPSO(d);
        };

        auto makeSinglePSO = [&](NSString* vsName, NSString* fsName, MTLPixelFormat fmt, bool blend, bool depthTarget) -> id<MTLRenderPipelineState> {
            MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
            d.vertexFunction = [library_ newFunctionWithName:vsName];
            d.fragmentFunction = [library_ newFunctionWithName:fsName];
            d.colorAttachments[0].pixelFormat = fmt;
            if (blend) {
                d.colorAttachments[0].blendingEnabled = YES;
                d.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
                d.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
                d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            }
            if (depthTarget) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            return buildRenderPSO(d);
        };

        id<MTLFunction> pbrFs = [library_ newFunctionWithName:@"pbr_fs"];
        id<MTLFunction> pbrOpaqueFs = [library_ newFunctionWithName:@"pbr_opaque_fs"];
        id<MTLFunction> pbrOpaqueFn = pbrOpaqueFs ? pbrOpaqueFs : pbrFs;
        id<MTLFunction> skyFs = [library_ newFunctionWithName:@"sky_atmosphere_fs"];
        sky_pso_ = makeMRTPSO(@"fullscreen_vs", skyFs, false);
        pbr_opaque_pso_ = makeMRTPSO(@"pbr_vs", pbrOpaqueFn, false);
        pbr_masked_pso_ = makeMRTPSO(@"pbr_vs", pbrFs, false);
        {
            MTLRenderPipelineDescriptor* idesc = [[MTLRenderPipelineDescriptor alloc] init];
            idesc.vertexFunction = [library_ newFunctionWithName:@"pbr_indirect_vs"];
            id<MTLFunction> indOpaqueFs = [library_ newFunctionWithName:@"pbr_indirect_opaque_fs"];
            id<MTLFunction> indMaskedFs = [library_ newFunctionWithName:@"pbr_indirect_fs"];
            idesc.fragmentFunction = indOpaqueFs ? indOpaqueFs : indMaskedFs;
            idesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            idesc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
            idesc.colorAttachments[2].pixelFormat = MTLPixelFormatRG8Unorm;
            idesc.colorAttachments[3].pixelFormat = MTLPixelFormatRG11B10Float;
            idesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            idesc.supportIndirectCommandBuffers = YES;
            pbr_indirect_opaque_pso_ = (idesc.vertexFunction && idesc.fragmentFunction) ? buildRenderPSO(idesc) : nil;
            idesc.fragmentFunction = indMaskedFs;
            pbr_indirect_masked_pso_ = (idesc.vertexFunction && idesc.fragmentFunction) ? buildRenderPSO(idesc) : nil;
        }
        pbr_translucent_pso_ = makeMRTPSO(@"pbr_vs", pbrFs, true);
        pbr_instanced_opaque_pso_ = makeMRTPSO(@"pbr_instanced_vs", pbrOpaqueFn, false);
        pbr_instanced_masked_pso_ = makeMRTPSO(@"pbr_instanced_vs", pbrFs, false);
        pbr_instanced_translucent_pso_ = makeMRTPSO(@"pbr_instanced_vs", pbrFs, true);
        if (supports_metal3_ && !is_paravirtual_ && [device_ supportsRaytracing]) {
            id<MTLFunction> pbrTransRtFs = [library_ newFunctionWithName:@"pbr_translucent_rt_fs"];
            if (pbrTransRtFs) {
                pbr_translucent_rt_pso_ = makeMRTPSO(@"pbr_vs", pbrTransRtFs, true);
                pbr_instanced_translucent_rt_pso_ = makeMRTPSO(@"pbr_instanced_vs", pbrTransRtFs, true);
            }
        }
        decal_pso_ = makeSinglePSO(@"decal_vs", @"decal_fs", MTLPixelFormatRGBA16Float, true, false);
        gtao_pso_ = makeSinglePSO(@"fullscreen_vs", @"gtao_fs", MTLPixelFormatR8Unorm, false, false);
        gtao_blur_pso_ = makeSinglePSO(@"fullscreen_vs", @"gtao_blur_fs", MTLPixelFormatR8Unorm, false, false);
        viogi_pso_ = makeSinglePSO(@"fullscreen_vs", @"viogi_composite_fs", MTLPixelFormatRGBA16Float, false, false);
        volumetric_clouds_3d_pso_ = makeSinglePSO(@"fullscreen_vs", @"volumetric_clouds_3d_fs", MTLPixelFormatRGBA16Float, false, false);
        fluid3d_raymarch_pso_ = makeSinglePSO(@"fullscreen_vs", @"fluid3d_raymarch_fs", MTLPixelFormatRGBA16Float, true, false);
        {
            // Issue #64/#65: RGBA16Float velocity (xy=vel, z=valid_mask) + hardware-instanced variant
            MTLRenderPipelineDescriptor* vpd = [[MTLRenderPipelineDescriptor alloc] init];
            vpd.vertexFunction = [library_ newFunctionWithName:@"object_vel_pick_vs"];
            vpd.fragmentFunction = [library_ newFunctionWithName:@"object_vel_pick_fs"];
            vpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            vpd.colorAttachments[1].pixelFormat = MTLPixelFormatR32Uint;
            vpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            object_vel_pick_pso_ = (vpd.vertexFunction && vpd.fragmentFunction) ? buildRenderPSO(vpd) : nil;

            vpd.vertexFunction = [library_ newFunctionWithName:@"object_vel_pick_instanced_vs"];
            object_vel_pick_instanced_pso_ = (vpd.vertexFunction && vpd.fragmentFunction) ? buildRenderPSO(vpd) : nil;
        }
        bloom_thresh_pso_ = makeSinglePSO(@"fullscreen_vs", @"bloom_threshold_fs", MTLPixelFormatRGBA16Float, false, false);
        bloom_down_pso_ = makeSinglePSO(@"fullscreen_vs", @"bloom_down_fs", MTLPixelFormatRGBA16Float, false, false);
        bloom_up_pso_ = makeSinglePSO(@"fullscreen_vs", @"bloom_up_fs", MTLPixelFormatRGBA16Float, false, false);
        tonemap_only_pso_ = makeSinglePSO(@"fullscreen_vs", @"tonemap_only_fs", MTLPixelFormatBGRA8Unorm, false, false);
        hud_pso_ = makeSinglePSO(@"hud_vs", @"hud_fs", MTLPixelFormatBGRA8Unorm, true, false);
        {
            // Issue #67: Merged Pass-6 HUD PSO (color0=BGRA8Unorm blended, color1=RGBA16Float WriteMaskNone)
            MTLRenderPipelineDescriptor* hm = [[MTLRenderPipelineDescriptor alloc] init];
            hm.vertexFunction = [library_ newFunctionWithName:@"hud_vs"];
            hm.fragmentFunction = [library_ newFunctionWithName:@"hud_fs"];
            hm.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            hm.colorAttachments[0].blendingEnabled = YES;
            hm.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
            hm.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
            hm.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            hm.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            hm.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
            hm.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            hm.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            hm.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
            hud_mrt_pso_ = (hm.vertexFunction && hm.fragmentFunction) ? buildRenderPSO(hm) : nil;
        }

        {
            MTLRenderPipelineDescriptor* td = [[MTLRenderPipelineDescriptor alloc] init];
            td.vertexFunction = [library_ newFunctionWithName:@"fullscreen_vs"];
            td.fragmentFunction = [library_ newFunctionWithName:@"taa_tonemap_fs"];
            td.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            td.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            taa_tonemap_pso_ = buildRenderPSO(td);
        }

        {
            MTLRenderPipelineDescriptor* sd = [[MTLRenderPipelineDescriptor alloc] init];
            sd.vertexFunction = [library_ newFunctionWithName:@"shadow_vs"];
            sd.fragmentFunction = nil;
            sd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            shadow_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"shadow_instanced_vs"];
            shadow_instanced_pso_ = sd.vertexFunction ? buildRenderPSO(sd) : nil;

            sd.vertexFunction = [library_ newFunctionWithName:@"local_shadow_vs"];
            local_shadow_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"local_shadow_instanced_vs"];
            local_shadow_instanced_pso_ = sd.vertexFunction ? buildRenderPSO(sd) : nil;

            sd.vertexFunction = [library_ newFunctionWithName:@"point_shadow_vs"];
            point_shadow_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"point_shadow_instanced_vs"];
            point_shadow_instanced_pso_ = sd.vertexFunction ? buildRenderPSO(sd) : nil;

            sd.vertexFunction = [library_ newFunctionWithName:@"vsm_page_depth_vs"];
            vsm_page_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"vsm_page_depth_instanced_vs"];
            vsm_page_instanced_pso_ = sd.vertexFunction ? buildRenderPSO(sd) : nil;

            sd.vertexFunction = [library_ newFunctionWithName:@"vsm_clear_tile_vs"];
            vsm_clear_tile_pso_ = buildRenderPSO(sd);

            id<MTLFunction> maskedFs = [library_ newFunctionWithName:@"shadow_masked_fs"];
            sd.fragmentFunction = maskedFs;
            sd.vertexFunction = [library_ newFunctionWithName:@"shadow_masked_vs"];
            shadow_masked_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"shadow_masked_instanced_vs"];
            shadow_masked_instanced_pso_ = sd.vertexFunction ? buildRenderPSO(sd) : nil;

            sd.vertexFunction = [library_ newFunctionWithName:@"local_shadow_masked_vs"];
            local_shadow_masked_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"local_shadow_masked_instanced_vs"];
            local_shadow_masked_instanced_pso_ = sd.vertexFunction ? buildRenderPSO(sd) : nil;

            sd.vertexFunction = [library_ newFunctionWithName:@"point_shadow_masked_vs"];
            point_shadow_masked_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"point_shadow_masked_instanced_vs"];
            point_shadow_masked_instanced_pso_ = sd.vertexFunction ? buildRenderPSO(sd) : nil;
        }

        if (@available(macOS 13.0, *)) {
            meshlet_object_fn_ = [library_ newFunctionWithName:@"meshlet_object_stage"];
            meshlet_mesh_fn_ = [library_ newFunctionWithName:@"meshlet_mesh_stage"];
            if (meshlet_object_fn_ && meshlet_mesh_fn_ && pbrFs) {
                MTLMeshRenderPipelineDescriptor* md = [[MTLMeshRenderPipelineDescriptor alloc] init];
                md.objectFunction = meshlet_object_fn_;
                md.meshFunction = meshlet_mesh_fn_;
                md.fragmentFunction = pbrOpaqueFn;
                md.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
                md.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
                md.colorAttachments[2].pixelFormat = MTLPixelFormatRG8Unorm;
                md.colorAttachments[3].pixelFormat = MTLPixelFormatRG11B10Float;
                md.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                md.maxTotalThreadsPerObjectThreadgroup = 32;
                md.maxTotalThreadsPerMeshThreadgroup = 64;
                if (binary_archive_) md.binaryArchives = @[binary_archive_];
                NSError* merr = nil;
                meshlet_pbr_pso_ = [device_ newRenderPipelineStateWithMeshDescriptor:md
                                                                             options:MTLPipelineOptionNone
                                                                          reflection:nil
                                                                               error:&merr];
                if (meshlet_pbr_pso_ && binary_archive_) {
                    NSError* addErr = nil;
                    if ([binary_archive_ addMeshRenderPipelineFunctionsWithDescriptor:md error:&addErr]) {
                        binary_archive_dirty_ = true;
                    }
                }
                md.fragmentFunction = pbrFs;
                meshlet_pbr_masked_pso_ = [device_ newRenderPipelineStateWithMeshDescriptor:md
                                                                                    options:MTLPipelineOptionNone
                                                                                 reflection:nil
                                                                                      error:&merr];
                if (meshlet_pbr_masked_pso_ && binary_archive_) {
                    NSError* addErr = nil;
                    if ([binary_archive_ addMeshRenderPipelineFunctionsWithDescriptor:md error:&addErr]) {
                        binary_archive_dirty_ = true;
                    }
                }
            }
        }

        return sky_pso_ && pbr_opaque_pso_ && pbr_translucent_pso_ && pbr_instanced_opaque_pso_ &&
               decal_pso_ && gtao_pso_ && gtao_blur_pso_ && viogi_pso_ &&
               bloom_thresh_pso_ && bloom_down_pso_ && bloom_up_pso_ && taa_tonemap_pso_ && hud_pso_ &&
               shadow_pso_ && local_shadow_pso_ && shadow_masked_pso_ && local_shadow_masked_pso_ &&
               point_shadow_pso_ && point_shadow_masked_pso_;
    }

    static NSUInteger AlignUp(NSUInteger val, NSUInteger align) {
        if (align <= 1u) return val;
        return (val + align - 1u) & ~(align - 1u);
    }

    // Issues #61/#72: Minimal core targets + MTLHeap placement aliasing + cached Hi-Z mip views + lazy feature targets
    void CreateTargets(int w, int h) {
        allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, target_gpu_bytes_);
        target_gpu_bytes_ = 0;

        render_w_ = std::max(16, static_cast<int>(std::lrint(static_cast<float>(w) * render_scale_)));
        render_h_ = std::max(16, static_cast<int>(std::lrint(static_cast<float>(h) * render_scale_)));
        if (render_scale_ >= 0.99f) { render_w_ = w; render_h_ = h; }

        // Release all lazily allocated feature targets on resize so baseline VRAM stays minimal!
        scene_color_copy_tex_ = nil;
        scene_depth_copy_tex_ = nil;
        hdr_cloud_tmp_tex_ = nil;
        sparse_gi_raw_tex_ = nil;
        object_vel_tex_ = nil;
        actor_id_tex_ = nil;
        last_frame_ran_vel_pass_ = false;
        visbuf_hw_id_tex_ = nil;
        visbuf_resolved_depth_tex_ = nil;
        visbuf_sw_vis64_buf_ = nil;
        rt_out_tex_ = nil;
        dummy_write_tex_ = nil;
        rt_refl_ao_raw_tex_ = nil;
        rt_refl_ao_hist_[0] = nil; rt_refl_ao_hist_[1] = nil;
        rt_refl_ao_idx_ = 0;
        rt_refl_ao_initialized_ = false;
        rt_target_gpu_bytes_ = 0u;
        rt_refl_ao_target_gpu_bytes_ = 0u;
        rt_sun_shadow_raw_tex_ = nil;
        rt_sun_shadow_hist_[0] = nil; rt_sun_shadow_hist_[1] = nil;
        rt_sun_shadow_idx_ = 0u;
        rt_sun_shadow_initialized_ = false;
        rt_restir_di_res_[0] = nil; rt_restir_di_res_[1] = nil;
        rt_restir_di_raw_tex_ = nil;
        rt_restir_di_hist_[0] = nil; rt_restir_di_hist_[1] = nil;
        rt_restir_di_idx_ = 0u;
        rt_restir_di_initialized_ = false;
        rt_direct_target_gpu_bytes_ = 0u;
        rt_restir_init_rad_ = nil;
        rt_restir_init_meta_ = nil;
        rt_restir_rad_[0] = nil; rt_restir_rad_[1] = nil;
        rt_restir_meta_[0] = nil; rt_restir_meta_[1] = nil;
        rt_restir_initialized_ = false;
        rt_restir_idx_ = 0;
        rt_hist_tex_[0] = nil; rt_hist_tex_[1] = nil;
        rt_moments_tex_[0] = nil; rt_moments_tex_[1] = nil;
        rt_denoise_tex_[0] = nil; rt_denoise_tex_[1] = nil;
        rt_prev_depth_tex_ = nil;
        rt_prev_normal_tex_ = nil;
        rt_svgf_initialized_ = false;
        rt_svgf_hist_idx_ = 0;
        transient_heap_ = nil;
        transient_fence_ = [device_ newFence];

        auto makeTex = [&](MTLPixelFormat fmt, int tw, int th, MTLStorageMode mode, uint64_t bpp,
                           MTLTextureUsage extra_usage = 0) -> id<MTLTexture> {
            MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                         width:static_cast<NSUInteger>(std::max(1, tw))
                                                                                        height:static_cast<NSUInteger>(std::max(1, th))
                                                                                     mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | extra_usage;
            d.storageMode = mode;
            target_gpu_bytes_ += static_cast<uint64_t>(std::max(1, tw)) * static_cast<uint64_t>(std::max(1, th)) * bpp;
            return [device_ newTextureWithDescriptor:d];
        };

        offscreen_color_  = makeTex(MTLPixelFormatBGRA8Unorm,  w, h, MTLStorageModeShared,  4);
        depth_tex_        = makeTex(MTLPixelFormatDepth32Float, render_w_, render_h_, MTLStorageModePrivate, 4);
        hdr_color_tex_    = makeTex(MTLPixelFormatRGBA16Float, render_w_, render_h_, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        normal_rough_tex_ = makeTex(MTLPixelFormatRGBA8Unorm,  render_w_, render_h_, MTLStorageModePrivate, 4, MTLTextureUsageShaderWrite);
        rt_recv_tex_      = makeTex(MTLPixelFormatRG8Unorm,    render_w_, render_h_, MTLStorageModePrivate, 2, MTLTextureUsageShaderWrite);
        sun_direct_tex_   = makeTex(MTLPixelFormatRG11B10Float,render_w_, render_h_, MTLStorageModePrivate, 4, MTLTextureUsageShaderWrite);
        hdr_lit_tex_      = makeTex(MTLPixelFormatRGBA16Float, render_w_, render_h_, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);

        // MetalFX temporal scaler targets when render_scale_ < 1.0 OR r.MetalFX.NativeAA=1 (1.0x native AA + reactive mask!)
        metalfx_scaler_ = nil;
        motion_vec_tex_ = nil;
        reactive_mask_tex_ = nil;
        upscaled_hdr_tex_ = nil;
        if (render_scale_ < 0.99f || native_taa_enabled_) {
            if (@available(macOS 13.0, *)) {
                if ([MTLFXTemporalScalerDescriptor class] && [MTLFXTemporalScalerDescriptor supportsDevice:device_]) {
                    motion_vec_tex_ = makeTex(MTLPixelFormatRG16Float, render_w_, render_h_, MTLStorageModePrivate, 4, MTLTextureUsageShaderWrite);
                    upscaled_hdr_tex_ = makeTex(MTLPixelFormatRGBA16Float, w, h, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
                    MTLFXTemporalScalerDescriptor* fd = [[MTLFXTemporalScalerDescriptor alloc] init];
                    fd.colorTextureFormat = MTLPixelFormatRGBA16Float;
                    fd.depthTextureFormat = MTLPixelFormatDepth32Float;
                    fd.motionTextureFormat = MTLPixelFormatRG16Float;
                    fd.outputTextureFormat = MTLPixelFormatRGBA16Float;
                    fd.inputWidth = static_cast<NSUInteger>(render_w_);
                    fd.inputHeight = static_cast<NSUInteger>(render_h_);
                    fd.outputWidth = static_cast<NSUInteger>(w);
                    fd.outputHeight = static_cast<NSUInteger>(h);
                    fd.autoExposureEnabled = NO;
                    if (@available(macOS 14.4, *)) {
                        reactive_mask_tex_ = makeTex(MTLPixelFormatR8Unorm, render_w_, render_h_, MTLStorageModePrivate, 1, MTLTextureUsageShaderWrite);
                        if (reactive_mask_tex_) {
                            fd.reactiveMaskTextureEnabled = YES;
                            fd.reactiveMaskTextureFormat = MTLPixelFormatR8Unorm;
                        }
                    }
                    metalfx_scaler_ = [fd newTemporalScalerWithDevice:device_];
                    if (!metalfx_scaler_) {
                        reactive_mask_tex_ = nil;
                    }
                }
            }
        }

        // Issue #72: Skip TAA history targets when MetalFX temporal upscaler is active!
        taa_hist_tex_[0] = nil;
        taa_hist_tex_[1] = nil;
        if (!metalfx_scaler_) {
            taa_hist_tex_[0] = makeTex(MTLPixelFormatRGBA16Float, w, h, MTLStorageModePrivate, 8);
            taa_hist_tex_[1] = makeTex(MTLPixelFormatRGBA16Float, w, h, MTLStorageModePrivate, 8);
        }

        // Issue #72: Transient MTLHeap (MTLHeapTypePlacement + MTLFence) aliasing VisBuf targets with GTAO + Bloom!
        const int rhw = std::max(1, render_w_ / 2), rhh = std::max(1, render_h_ / 2);
        const int hw = std::max(1, w / 2), hh = std::max(1, h / 2);
        const int qw = std::max(1, w / 4), qh = std::max(1, h / 4);
        const int ew = std::max(1, w / 8), eh = std::max(1, h / 8);

        auto makeHeapDesc = [](MTLPixelFormat fmt, int tw, int th, MTLTextureUsage extra_usage = 0) -> MTLTextureDescriptor* {
            MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                         width:static_cast<NSUInteger>(std::max(1, tw))
                                                                                        height:static_cast<NSUInteger>(std::max(1, th))
                                                                                     mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | extra_usage;
            d.storageMode = MTLStorageModePrivate;
            d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            return d;
        };

        MTLTextureDescriptor* gtao0_d = makeHeapDesc(MTLPixelFormatR8Unorm, rhw, rhh);
        MTLTextureDescriptor* gtao1_d = makeHeapDesc(MTLPixelFormatR8Unorm, rhw, rhh);
        MTLTextureDescriptor* bd0_d   = makeHeapDesc(MTLPixelFormatRGBA16Float, hw, hh);
        MTLTextureDescriptor* bd1_d   = makeHeapDesc(MTLPixelFormatRGBA16Float, qw, qh);
        MTLTextureDescriptor* bd2_d   = makeHeapDesc(MTLPixelFormatRGBA16Float, ew, eh);
        MTLTextureDescriptor* bu1_d   = makeHeapDesc(MTLPixelFormatRGBA16Float, qw, qh);
        MTLTextureDescriptor* bu0_d   = makeHeapDesc(MTLPixelFormatRGBA16Float, hw, hh);

        MTLTextureDescriptor* vb_hw_d  = makeHeapDesc(MTLPixelFormatR32Uint, render_w_, render_h_);
        MTLTextureDescriptor* vb_dep_d = makeHeapDesc(MTLPixelFormatR32Float, render_w_, render_h_, MTLTextureUsageShaderWrite);

        auto measureSeq = [&](std::initializer_list<MTLTextureDescriptor*> descs, std::vector<NSUInteger>& offsets) -> NSUInteger {
            NSUInteger cur = 0;
            offsets.clear();
            for (MTLTextureDescriptor* d : descs) {
                MTLSizeAndAlign sa = [device_ heapTextureSizeAndAlignWithDescriptor:d];
                cur = AlignUp(cur, sa.align);
                offsets.push_back(cur);
                cur += sa.size;
            }
            return cur;
        };

        std::vector<NSUInteger> post_offs, vb_offs;
        const NSUInteger post_bytes = measureSeq({gtao0_d, gtao1_d, bd0_d, bd1_d, bd2_d, bu1_d, bu0_d}, post_offs);
        const NSUInteger vb_bytes   = measureSeq({vb_hw_d, vb_dep_d}, vb_offs);
        const NSUInteger heap_bytes = std::max(post_bytes, vb_bytes);

        if (@available(macOS 10.15, *)) {
            if (!is_paravirtual_ && heap_bytes > 0u) {
                MTLHeapDescriptor* hd = [[MTLHeapDescriptor alloc] init];
                hd.type = MTLHeapTypePlacement;
                hd.storageMode = MTLStorageModePrivate;
                hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                hd.size = AlignUp(heap_bytes, 65536u);
                transient_heap_ = [device_ newHeapWithDescriptor:hd];
            }
        }

        if (transient_heap_) {
            gtao_tex_          = [transient_heap_ newTextureWithDescriptor:gtao0_d offset:post_offs[0]];
            gtao_blur_tex_     = [transient_heap_ newTextureWithDescriptor:gtao1_d offset:post_offs[1]];
            bloom_down_tex_[0] = [transient_heap_ newTextureWithDescriptor:bd0_d   offset:post_offs[2]];
            bloom_down_tex_[1] = [transient_heap_ newTextureWithDescriptor:bd1_d   offset:post_offs[3]];
            bloom_down_tex_[2] = [transient_heap_ newTextureWithDescriptor:bd2_d   offset:post_offs[4]];
            bloom_up_tex_[1]   = [transient_heap_ newTextureWithDescriptor:bu1_d   offset:post_offs[5]];
            bloom_up_tex_[0]   = [transient_heap_ newTextureWithDescriptor:bu0_d   offset:post_offs[6]];
            target_gpu_bytes_ += static_cast<uint64_t>(transient_heap_.size);
        }
        if (!gtao_tex_ || !gtao_blur_tex_ || !bloom_down_tex_[0] || !bloom_up_tex_[0]) {
            transient_heap_    = nil;
            gtao_tex_          = makeTex(MTLPixelFormatR8Unorm,     rhw, rhh, MTLStorageModePrivate, 1);
            gtao_blur_tex_     = makeTex(MTLPixelFormatR8Unorm,     rhw, rhh, MTLStorageModePrivate, 1);
            bloom_down_tex_[0] = makeTex(MTLPixelFormatRGBA16Float, hw, hh, MTLStorageModePrivate, 8);
            bloom_down_tex_[1] = makeTex(MTLPixelFormatRGBA16Float, qw, qh, MTLStorageModePrivate, 8);
            bloom_down_tex_[2] = makeTex(MTLPixelFormatRGBA16Float, ew, eh, MTLStorageModePrivate, 8);
            bloom_up_tex_[1]   = makeTex(MTLPixelFormatRGBA16Float, qw, qh, MTLStorageModePrivate, 8);
            bloom_up_tex_[0]   = makeTex(MTLPixelFormatRGBA16Float, hw, hh, MTLStorageModePrivate, 8);
        }

        // Full mip-chain Hi-Z R32Float depth pyramid + pre-created cached per-mip views (#61)
        hiz_mip_views_.clear();
        {
            const uint32_t max_dim = static_cast<uint32_t>(std::max(1, std::max(render_w_, render_h_)));
            uint32_t mips = 1u;
            uint32_t tmp = max_dim;
            while (tmp > 1u) { tmp >>= 1u; mips++; }
            MTLTextureDescriptor* hd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                                          width:static_cast<NSUInteger>(std::max(1, render_w_))
                                                                                         height:static_cast<NSUInteger>(std::max(1, render_h_))
                                                                                      mipmapped:YES];
            hd.mipmapLevelCount = mips;
            hd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            hd.storageMode = MTLStorageModePrivate;
            hiz_tex_ = [device_ newTextureWithDescriptor:hd];
            hiz_mip_count_ = mips;
            hiz_valid_ = false;
            if (hiz_tex_) {
                hiz_mip_views_.reserve(mips);
                for (uint32_t m = 0u; m < mips; ++m) {
                    id<MTLTexture> mv = [hiz_tex_ newTextureViewWithPixelFormat:MTLPixelFormatR32Float
                                                                    textureType:MTLTextureType2D
                                                                         levels:NSMakeRange(m, 1)
                                                                         slices:NSMakeRange(0, 1)];
                    if (!mv) break;
                    hiz_mip_views_.push_back(mv);
                }
            }
            target_gpu_bytes_ += static_cast<uint64_t>(std::max(1, render_w_)) * static_cast<uint64_t>(std::max(1, render_h_)) * 5ULL;
        }

        allocated_gpu_bytes_ += target_gpu_bytes_;
        taa_initialized_ = false;
        metalfx_history_valid_ = false;
        taa_hist_idx_ = 0;
    }

    // Issue #72: Lazy on-demand feature target allocators (0 MB VRAM until feature is actually enabled!)
    id<MTLTexture> MakeLazyTarget2D(MTLPixelFormat fmt, int tw, int th, uint64_t bpp, MTLTextureUsage extra_usage = 0) {
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                     width:static_cast<NSUInteger>(std::max(1, tw))
                                                                                    height:static_cast<NSUInteger>(std::max(1, th))
                                                                                 mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | extra_usage;
        d.storageMode = MTLStorageModePrivate;
        id<MTLTexture> t = [device_ newTextureWithDescriptor:d];
        if (t) {
            const uint64_t bytes = static_cast<uint64_t>(std::max(1, tw)) * static_cast<uint64_t>(std::max(1, th)) * bpp;
            target_gpu_bytes_ += bytes;
            allocated_gpu_bytes_ += bytes;
        }
        return t;
    }

    void EnsureTranslucentCopyTargets() {
        if (!scene_color_copy_tex_) {
            scene_color_copy_tex_ = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, render_w_, render_h_, 8);
        }
        if (!scene_depth_copy_tex_) {
            scene_depth_copy_tex_ = MakeLazyTarget2D(MTLPixelFormatDepth32Float, render_w_, render_h_, 4);
        }
    }

    void EnsureObjectVelTargets() {
        if (!object_vel_tex_) {
            // Issue #64/#67: Private RGBA16Float (xy=velocity, z=valid_mask)
            object_vel_tex_ = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, render_w_, render_h_, 8);
        }
        if (!actor_id_tex_) {
            actor_id_tex_ = MakeLazyTarget2D(MTLPixelFormatR32Uint, render_w_, render_h_, 4);
        }
    }

    void EnsureFroxelTargets() {
        if (froxel_scatter_tex_ && froxel_accum_tex_) return;
        MTLTextureDescriptor* f3d = [[MTLTextureDescriptor alloc] init];
        f3d.textureType = MTLTextureType3D;
        f3d.pixelFormat = MTLPixelFormatRGBA16Float;
        f3d.width = 160; f3d.height = 90; f3d.depth = 64;
        f3d.mipmapLevelCount = 1;
        f3d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        f3d.storageMode = MTLStorageModePrivate;
        froxel_scatter_tex_ = [device_ newTextureWithDescriptor:f3d];
        froxel_accum_tex_   = [device_ newTextureWithDescriptor:f3d];
        if (froxel_scatter_tex_ && froxel_accum_tex_) {
            const uint64_t bytes = 160ULL * 90ULL * 64ULL * 8ULL * 2ULL;
            target_gpu_bytes_ += bytes;
            allocated_gpu_bytes_ += bytes;
        }
    }

    void EnsureCloudAndSparseGiTargets(bool need_sparse_gi, bool need_clouds) {
        if (!hdr_cloud_tmp_tex_) {
            hdr_cloud_tmp_tex_ = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, render_w_, render_h_, 8, MTLTextureUsageShaderWrite);
        }
        if (need_sparse_gi && !sparse_gi_raw_tex_) {
            // Issue #73: Half-resolution Sparse GI gather target (4x fewer ray-marched pixels!)
            const int sw = std::max(1, render_w_ / 2);
            const int sh = std::max(1, render_h_ / 2);
            sparse_gi_raw_tex_ = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, sw, sh, 8, MTLTextureUsageShaderWrite);
        }
        if (need_clouds && !cloud_noise_3d_tex_) {
            MTLTextureDescriptor* cnd = [[MTLTextureDescriptor alloc] init];
            cnd.textureType = MTLTextureType3D;
            cnd.pixelFormat = MTLPixelFormatRGBA8Unorm;
            cnd.width = 64; cnd.height = 64; cnd.depth = 64;
            cnd.mipmapLevelCount = 1;
            cnd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            cnd.storageMode = MTLStorageModePrivate;
            cloud_noise_3d_tex_ = [device_ newTextureWithDescriptor:cnd];
            cloud_noise_3d_baked_ = false;
            if (cloud_noise_3d_tex_) {
                const uint64_t bytes = 64ULL * 64ULL * 64ULL * 4ULL;
                target_gpu_bytes_ += bytes;
                allocated_gpu_bytes_ += bytes;
            }
        }
    }

    void ReleaseRtDivisorTargets() {
        if (target_gpu_bytes_ >= rt_refl_ao_target_gpu_bytes_) target_gpu_bytes_ -= rt_refl_ao_target_gpu_bytes_;
        if (allocated_gpu_bytes_ >= rt_refl_ao_target_gpu_bytes_) allocated_gpu_bytes_ -= rt_refl_ao_target_gpu_bytes_;
        rt_refl_ao_target_gpu_bytes_ = 0u;
        rt_refl_ao_raw_tex_ = nil;
        rt_refl_ao_hist_[0] = nil; rt_refl_ao_hist_[1] = nil;
        rt_refl_ao_idx_ = 0;
        rt_refl_ao_initialized_ = false;
    }

    void ReleaseRtTargets() {
        const uint64_t total_rt_bytes = rt_target_gpu_bytes_ + rt_refl_ao_target_gpu_bytes_ + rt_direct_target_gpu_bytes_;
        if (target_gpu_bytes_ >= total_rt_bytes) target_gpu_bytes_ -= total_rt_bytes;
        if (allocated_gpu_bytes_ >= total_rt_bytes) allocated_gpu_bytes_ -= total_rt_bytes;
        rt_target_gpu_bytes_ = 0u;
        rt_refl_ao_target_gpu_bytes_ = 0u;
        rt_direct_target_gpu_bytes_ = 0u;
        rt_out_tex_ = nil;
        dummy_write_tex_ = nil;
        rt_refl_ao_raw_tex_ = nil;
        rt_refl_ao_hist_[0] = nil; rt_refl_ao_hist_[1] = nil;
        rt_refl_ao_idx_ = 0;
        rt_refl_ao_initialized_ = false;
        rt_sun_shadow_raw_tex_ = nil;
        rt_sun_shadow_hist_[0] = nil; rt_sun_shadow_hist_[1] = nil;
        rt_sun_shadow_idx_ = 0u;
        rt_sun_shadow_initialized_ = false;
        rt_restir_di_res_[0] = nil; rt_restir_di_res_[1] = nil;
        rt_restir_di_raw_tex_ = nil;
        rt_restir_di_hist_[0] = nil; rt_restir_di_hist_[1] = nil;
        rt_restir_di_idx_ = 0u;
        rt_restir_di_initialized_ = false;
        rt_restir_init_rad_ = nil;
        rt_restir_init_meta_ = nil;
        rt_restir_rad_[0] = nil; rt_restir_rad_[1] = nil;
        rt_restir_meta_[0] = nil; rt_restir_meta_[1] = nil;
        rt_hist_tex_[0] = nil; rt_hist_tex_[1] = nil;
        rt_moments_tex_[0] = nil; rt_moments_tex_[1] = nil;
        rt_denoise_tex_[0] = nil; rt_denoise_tex_[1] = nil;
        rt_prev_depth_tex_ = nil;
        rt_prev_normal_tex_ = nil;
        rt_restir_initialized_ = false;
        rt_restir_idx_ = 0;
        rt_svgf_initialized_ = false;
        rt_svgf_hist_idx_ = 0;
    }

    void EnsureRtTargets() {
        if (rt_out_tex_ && rt_refl_ao_raw_tex_) return;
        const int div = (rt_res_divisor_ >= 4u) ? 4 : 2;
        const int rhw = std::max(1, render_w_ / div);
        const int rhh = std::max(1, render_h_ / div);
        if (!rt_out_tex_) {
            const int giw = rt_diag_enabled_ ? rhw : std::max(1, render_w_ / 4);
            const int gih = rt_diag_enabled_ ? rhh : std::max(1, render_h_ / 4);
            const int gbw = rt_diag_enabled_ ? rhw : std::max(1, render_w_ / 2);
            const int gbh = rt_diag_enabled_ ? rhh : std::max(1, render_h_ / 2);
            const uint64_t bytes_before = target_gpu_bytes_;
            // Quarter-res diffuse Multi-Bounce RTGI + ReSTIR + 2-pass 3x3 SVGF (or 1/div-res in Issue #123 diagnostic mode)
            rt_out_tex_          = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            dummy_write_tex_     = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, 1,   1,   8, MTLTextureUsageShaderWrite);
            rt_restir_init_rad_  = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_restir_init_meta_ = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_restir_rad_[0]    = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_restir_rad_[1]    = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_restir_meta_[0]   = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_restir_meta_[1]   = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_hist_tex_[0]      = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_hist_tex_[1]      = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_moments_tex_[0]   = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_moments_tex_[1]   = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_denoise_tex_[0]   = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            rt_denoise_tex_[1]   = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, giw, gih, 8, MTLTextureUsageShaderWrite);
            // Fixed 1/2-res GBuffer history (preserved across Low <-> Medium divisor changes!)
            rt_prev_depth_tex_   = MakeLazyTarget2D(MTLPixelFormatR32Float,    gbw, gbh, 4, MTLTextureUsageShaderWrite);
            rt_prev_normal_tex_  = MakeLazyTarget2D(MTLPixelFormatRGBA8Unorm,  gbw, gbh, 4, MTLTextureUsageShaderWrite);
            rt_target_gpu_bytes_ = (target_gpu_bytes_ >= bytes_before) ? (target_gpu_bytes_ - bytes_before) : 0u;
            rt_restir_initialized_ = false;
            rt_restir_idx_ = 0;
            rt_svgf_initialized_ = false;
            rt_svgf_hist_idx_ = 0;
        }
        if (!rt_refl_ao_raw_tex_) {
            const uint64_t bytes_before = target_gpu_bytes_;
            // 1/div-res Sharp Specular Reflections + 2-Ray Sky/Cavity AO
            rt_refl_ao_raw_tex_  = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, rhw, rhh, 8, MTLTextureUsageShaderWrite);
            rt_refl_ao_hist_[0]  = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, rhw, rhh, 8, MTLTextureUsageShaderWrite);
            rt_refl_ao_hist_[1]  = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, rhw, rhh, 8, MTLTextureUsageShaderWrite);
            rt_refl_ao_target_gpu_bytes_ = (target_gpu_bytes_ >= bytes_before) ? (target_gpu_bytes_ - bytes_before) : 0u;
            rt_refl_ao_initialized_ = false;
            rt_refl_ao_idx_ = 0;
        }
    }

    void EnsureRtSunShadowTargets() {
        if (rt_sun_shadow_raw_tex_ && rt_sun_shadow_hist_[0] && rt_sun_shadow_hist_[1]) return;
        const uint64_t bytes_before = target_gpu_bytes_;
        rt_sun_shadow_raw_tex_ = MakeLazyTarget2D(MTLPixelFormatRG16Float, render_w_, render_h_, 4, MTLTextureUsageShaderWrite);
        rt_sun_shadow_hist_[0] = MakeLazyTarget2D(MTLPixelFormatRG16Float, render_w_, render_h_, 4, MTLTextureUsageShaderWrite);
        rt_sun_shadow_hist_[1] = MakeLazyTarget2D(MTLPixelFormatRG16Float, render_w_, render_h_, 4, MTLTextureUsageShaderWrite);
        rt_direct_target_gpu_bytes_ += (target_gpu_bytes_ >= bytes_before) ? (target_gpu_bytes_ - bytes_before) : 0u;
        rt_sun_shadow_idx_ = 0u;
        rt_sun_shadow_initialized_ = false;
    }

    void EnsureRtRestirDiTargets() {
        if (rt_restir_di_res_[0] && rt_restir_di_res_[1] && rt_restir_di_raw_tex_ &&
            rt_restir_di_hist_[0] && rt_restir_di_hist_[1]) return;
        const int diw = (render_w_ <= 640) ? render_w_ : std::max(1, render_w_ / 2);
        const int dih = (render_w_ <= 640) ? render_h_ : std::max(1, render_h_ / 2);
        const uint64_t bytes_before = target_gpu_bytes_;
        // Half-res temporal & validated-visibility reservoirs (RGBA32F) + full-res RGBA16F BRDF shade/temporal history (alpha = exact full-res linear distance in meters!)
        rt_restir_di_res_[0]  = MakeLazyTarget2D(MTLPixelFormatRGBA32Float, diw, dih, 16, MTLTextureUsageShaderWrite);
        rt_restir_di_res_[1]  = MakeLazyTarget2D(MTLPixelFormatRGBA32Float, diw, dih, 16, MTLTextureUsageShaderWrite);
        rt_restir_di_raw_tex_ = MakeLazyTarget2D(MTLPixelFormatRGBA32Float, diw, dih, 16, MTLTextureUsageShaderWrite);
        rt_restir_di_hist_[0] = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, render_w_, render_h_, 8, MTLTextureUsageShaderWrite);
        rt_restir_di_hist_[1] = MakeLazyTarget2D(MTLPixelFormatRGBA16Float, render_w_, render_h_, 8, MTLTextureUsageShaderWrite);
        rt_direct_target_gpu_bytes_ += (target_gpu_bytes_ >= bytes_before) ? (target_gpu_bytes_ - bytes_before) : 0u;
        rt_restir_di_idx_ = 0u;
        rt_restir_di_initialized_ = false;
    }

    void EnsureVisBufTargets() {
        if (!visbuf_hw_icb_ && !is_paravirtual_ && supports_metal3_) {
            if (@available(macOS 13.0, *)) {
                MTLIndirectCommandBufferDescriptor* vbd = [[MTLIndirectCommandBufferDescriptor alloc] init];
                vbd.commandTypes = MTLIndirectCommandTypeDraw;
                vbd.inheritBuffers = NO;
                vbd.inheritPipelineState = YES;
                vbd.maxVertexBufferBindCount = 8;
                vbd.maxFragmentBufferBindCount = 0;
                visbuf_hw_icb_ = [device_ newIndirectCommandBufferWithDescriptor:vbd
                                                                 maxCommandCount:kMaxVisBufTasks
                                                                         options:MTLResourceStorageModePrivate];
                if (visbuf_hw_icb_) {
                    const uint64_t rid = visbuf_hw_icb_.gpuResourceID._impl;
                    visbuf_hw_icb_arg_buf_ = [device_ newBufferWithBytes:&rid length:sizeof(uint64_t)
                                                                 options:MTLResourceStorageModeShared];
                }
            }
        }
        if (!visbuf_hw_id_tex_ || !visbuf_resolved_depth_tex_) {
            if (transient_heap_) {
                MTLTextureDescriptor* vb_hw_d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                                                   width:static_cast<NSUInteger>(render_w_)
                                                                                                  height:static_cast<NSUInteger>(render_h_)
                                                                                               mipmapped:NO];
                vb_hw_d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                vb_hw_d.storageMode = MTLStorageModePrivate;
                vb_hw_d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                MTLSizeAndAlign sa0 = [device_ heapTextureSizeAndAlignWithDescriptor:vb_hw_d];

                MTLTextureDescriptor* vb_dep_d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                                                    width:static_cast<NSUInteger>(render_w_)
                                                                                                   height:static_cast<NSUInteger>(render_h_)
                                                                                                mipmapped:NO];
                vb_dep_d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                vb_dep_d.storageMode = MTLStorageModePrivate;
                vb_dep_d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                MTLSizeAndAlign sa1 = [device_ heapTextureSizeAndAlignWithDescriptor:vb_dep_d];

                NSUInteger off0 = 0;
                NSUInteger off1 = AlignUp(sa0.size, sa1.align);
                if (off1 + sa1.size <= transient_heap_.size) {
                    visbuf_hw_id_tex_ = [transient_heap_ newTextureWithDescriptor:vb_hw_d offset:off0];
                    visbuf_resolved_depth_tex_ = [transient_heap_ newTextureWithDescriptor:vb_dep_d offset:off1];
                }
            }
            if (!visbuf_hw_id_tex_) {
                visbuf_hw_id_tex_ = MakeLazyTarget2D(MTLPixelFormatR32Uint, render_w_, render_h_, 4);
            }
            if (!visbuf_resolved_depth_tex_) {
                visbuf_resolved_depth_tex_ = MakeLazyTarget2D(MTLPixelFormatR32Float, render_w_, render_h_, 4, MTLTextureUsageShaderWrite);
            }
        }
        if (!visbuf_sw_vis64_buf_) {
            const size_t vb_pix = static_cast<size_t>(std::max(1, render_w_)) * static_cast<size_t>(std::max(1, render_h_));
            const size_t bytes = vb_pix * sizeof(uint64_t);
            visbuf_sw_vis64_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            if (visbuf_sw_vis64_buf_) {
                target_gpu_bytes_ += bytes;
                allocated_gpu_bytes_ += bytes;
            }
        }
    }

    CachedMeshBuffers* ResolveMesh(const RenderDrawItem& item) {
        auto it = mesh_cache_.find(item.mesh_id);
        if (it != mesh_cache_.end() && it->second.vbuf && it->second.ibuf) {
            if (!item.vertices || it->second.revision == item.geometry_revision) {
                return &it->second;
            }
        }
        if (!item.vertices || item.vertex_count == 0 || !item.indices || item.index_count < 3) {
            return nullptr;
        }
        UploadStaticMesh(item.mesh_id, item.vertices, item.vertex_count, item.indices, item.index_count, item.geometry_revision);
        auto it2 = mesh_cache_.find(item.mesh_id);
        return it2 != mesh_cache_.end() ? &it2->second : nullptr;
    }

    static constexpr uint32_t kMaxFramesInFlight = 3u;
    static constexpr uint32_t kMaxCounterSamples = 512u;
    static constexpr uint32_t kMaxVisBufTasks    = 65536u;

    struct FrameRingSlot {
        id<MTLBuffer> frame_cb_buf = nil;
        id<MTLCounterSampleBuffer> counter_buf = nil;
        id<MTLBuffer> bone_ring_buf = nil;
        id<MTLBuffer> prev_bone_ring_buf = nil;
        id<MTLBuffer> delta_ring_buf = nil;
        id<MTLBuffer> instance_ring_buf = nil;
        id<MTLBuffer> hud_ring_buf = nil;
        id<MTLBuffer> mpc_uniforms_buf = nil;
        id<MTLBuffer> vsm_page_table_buf = nil;
        id<MTLBuffer> indirect_records_buf = nil;
        id<MTLBuffer> indirect_mesh_refs_buf = nil;
        id<MTLBuffer> indirect_uniforms_buf = nil;
        id<MTLBuffer> indirect_tex_arg_buf = nil;
        id<MTLBuffer> indirect_tex_indices_buf = nil;
        id<MTLBuffer> indirect_custom_params_buf = nil;
        id<MTLBuffer> indirect_scene_args_buf = nil;
        id<MTLBuffer> indirect_counts_buf = nil;
        id<MTLBuffer> indirect_occluded_buf = nil;
        id<MTLBuffer> indirect_occluded_cnt_buf = nil;
        id<MTLBuffer> phase2_dispatch_args_buf = nil;
        id<MTLBuffer> hiz_refresh_args_buf = nil;
        std::vector<id<MTLBuffer>> meshlet_vis_ids_pool;
        std::vector<id<MTLBuffer>> meshlet_vis_args_pool;
        id<MTLBuffer> visbuf_draws_buf = nil;
        id<MTLBuffer> visbuf_hw_tasks_buf = nil;
        id<MTLBuffer> visbuf_sw_tasks_buf = nil;
        id<MTLBuffer> visbuf_task_counters_buf = nil;
        id<MTLBuffer> visbuf_sw_dispatch_args_buf = nil;
        id<MTLBuffer> visbuf_shade_dispatch_args_buf = nil;
        id<MTLBuffer> visbuf_tex_arg_buf = nil;
        id<MTLBuffer> visbuf_stats_buf = nil;
        id<MTLBuffer> clustered_lights_buf = nil;
        id<MTLBuffer> rt_diag_counts_buf = nil;
        id<MTLBuffer> vsm_page_req_buf = nil;
        bool          vsm_req_valid = false;
        int64_t       vsm_req_ox[4]{};
        int64_t       vsm_req_oy[4]{};
        int64_t       vsm_req_oz[4]{};
    };

    struct VisBufPoolAlloc {
        uint32_t vert_off = 0u;
        uint32_t meshlet_off = 0u;
        uint32_t mvert_off = 0u;
        uint32_t mtri_off = 0u;
        uint32_t vert_count = 0u;
        uint32_t meshlet_count = 0u;
        uint64_t last_used_frame = 0u;
    };

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLCommandQueue> async_compute_queue_ = nil;
    id<MTLEvent> async_compute_event_ = nil;
    id<MTLEvent> gfx_read_done_event_ = nil;
    uint64_t async_compute_signal_val_ = 0u;
    uint64_t gfx_read_done_signal_val_ = 0u;
    id<MTLCommandBuffer> last_async_cb_ = nil;
    id<MTLLibrary> library_ = nil;

    // Issue #67: Triple-buffered pipelining & hardware timestamp counters (#65)
    dispatch_semaphore_t in_flight_sem_ = nil;
    uint32_t frame_ring_idx_ = 0u;
    FrameRingSlot frame_slots_[kMaxFramesInFlight];
    id<MTLCommandBuffer> last_submitted_cb_ = nil;
    uint64_t submitted_frame_seq_ = 0u;
    std::atomic<uint64_t> completed_frame_seq_{0u};
    mutable std::mutex stats_mutex_;
    mutable std::condition_variable frame_complete_cv_;
    id<MTLCounterSet> timestamp_counter_set_ = nil;
    bool supports_stage_timestamps_ = false;
    bool gpu_timestamp_counters_enabled_ = true;
    bool explicit_gpu_profiling_ = false;
    uint64_t init_cal_cpu0_ = 0u;
    uint64_t init_cal_gpu0_ = 0u;
    uint64_t cached_cal_cpu0_ = 0u;
    uint64_t cached_cal_cpu1_ = 0u;
    uint64_t cached_cal_gpu0_ = 0u;
    uint64_t cached_cal_gpu1_ = 0u;
    bool has_clock_calibration_ = false;
    double last_clock_cal_time_s_ = 0.0;
    uint64_t last_resolved_timing_seq_ = 0u;
    GpuFrameTimingSummary last_frame_timing_summary_{};

    void FailArmedAsyncCaptureIfPending() {
        if (armed_capture_slot_idx_ >= 0 &&
            armed_capture_slot_idx_ < static_cast<int>(async_capture_slots_.size())) {
            auto& s = async_capture_slots_[static_cast<size_t>(armed_capture_slot_idx_)];
            s.armed = false;
            s.submitted = false;
            s.failed = true;
            armed_capture_slot_idx_ = -1;
        }
    }

    // Issue #155: Bounded Metal 3 async capture staging-buffer ring (independent MTLBuffers across Resize)
    struct MetalAsyncCaptureSlot {
        bool in_use = false;
        bool armed = false;
        bool submitted = false;
        bool failed = false;
        uint64_t handle = 0u;
        uint64_t frame_id = 0u;
        uint64_t tick_id = 0u;
        int width = 0;
        int height = 0;
        size_t bytes_per_row = 0u;
        size_t buf_bytes = 0u;
        id<MTLBuffer> staging_buf = nil;
        id<MTLCommandBuffer> cb = nil;
    };
    std::vector<MetalAsyncCaptureSlot> async_capture_slots_;
    int armed_capture_slot_idx_ = -1;
    id<MTLBuffer> sync_readback_buf_ = nil;
    size_t sync_readback_buf_bytes_ = 0u;
    std::vector<uint8_t> readback_bgra_scratch_;

    // Issue #68: Batched async staging upload encoder
    id<MTLCommandBuffer> pending_upload_cb_ = nil;
    id<MTLBlitCommandEncoder> pending_upload_blit_ = nil;
    std::vector<id<MTLBuffer>> pending_upload_staging_;
    std::vector<id<MTLTexture>> pending_upload_tex_keepalive_;
    std::deque<std::pair<uint64_t, id<MTLTexture>>> deferred_release_textures_;
    size_t pending_upload_bytes_ = 0u;

    id<MTLComputePipelineState> skin_pso_ = nil;
    id<MTLComputePipelineState> meshlet_cull_compact_pso_ = nil;
    id<MTLComputePipelineState> auto_exposure_hist_pso_ = nil;
    id<MTLComputePipelineState> auto_exposure_adapt_pso_ = nil;
    id<MTLComputePipelineState> sdf_gi_probe_pso_ = nil;
    id<MTLComputePipelineState> hiz_mip0_pso_ = nil;
    id<MTLComputePipelineState> hiz_down_pso_ = nil;
    id<MTLComputePipelineState> clustered_light_cull_pso_ = nil;
    id<MTLComputePipelineState> indirect_cull_pso_ = nil;
    id<MTLComputePipelineState> motion_vec_pso_ = nil;
    id<MTLComputePipelineState> froxel_inject_pso_ = nil;
    id<MTLComputePipelineState> froxel_integrate_pso_ = nil;
    id<MTLComputePipelineState> rt_trace_pso_ = nil;
    id<MTLRenderPipelineState> meshlet_pbr_pso_ = nil;
    id<MTLRenderPipelineState> meshlet_pbr_masked_pso_ = nil;
    id<MTLBinaryArchive> binary_archive_ = nil;
    mutable std::mutex custom_pso_mutex_;
    std::string shader_cache_path_;
    bool binary_archive_dirty_ = false;
    bool last_shader_cache_hit_ = false;
    double last_frame_gpu_ms_ = 0.0;
    std::deque<std::pair<uint64_t, double>> completed_gpu_frames_;
    id<MTLRenderPipelineState> sky_pso_ = nil;
    id<MTLRenderPipelineState> shadow_pso_ = nil;
    id<MTLRenderPipelineState> shadow_instanced_pso_ = nil;
    id<MTLRenderPipelineState> shadow_masked_pso_ = nil;
    id<MTLRenderPipelineState> shadow_masked_instanced_pso_ = nil;
    id<MTLRenderPipelineState> local_shadow_pso_ = nil;
    id<MTLRenderPipelineState> local_shadow_instanced_pso_ = nil;
    id<MTLRenderPipelineState> local_shadow_masked_pso_ = nil;
    id<MTLRenderPipelineState> local_shadow_masked_instanced_pso_ = nil;
    id<MTLRenderPipelineState> point_shadow_pso_ = nil;
    id<MTLRenderPipelineState> point_shadow_instanced_pso_ = nil;
    id<MTLRenderPipelineState> point_shadow_masked_pso_ = nil;
    id<MTLRenderPipelineState> point_shadow_masked_instanced_pso_ = nil;
    id<MTLRenderPipelineState> vsm_page_pso_ = nil;
    id<MTLRenderPipelineState> vsm_page_instanced_pso_ = nil;
    id<MTLRenderPipelineState> vsm_clear_tile_pso_ = nil;
    id<MTLComputePipelineState> vsm_mark_pso_ = nil;
    id<MTLComputePipelineState> particle_sim_pso_ = nil;
    id<MTLComputePipelineState> cloud_noise_3d_pso_ = nil;
    id<MTLComputePipelineState> ocean_wave_compute_pso_ = nil;
    id<MTLComputePipelineState> fluid3d_inject_pso_ = nil;
    id<MTLComputePipelineState> fluid3d_advect_pso_ = nil;
    id<MTLComputePipelineState> fluid3d_div_pso_ = nil;
    id<MTLComputePipelineState> fluid3d_jacobi_pso_ = nil;
    id<MTLComputePipelineState> fluid3d_project_pso_ = nil;
    id<MTLComputePipelineState> ocean_fft_spec_pso_ = nil;
    id<MTLComputePipelineState> ocean_fft_tg_1d_pso_ = nil;
    id<MTLComputePipelineState> ocean_fft_pass_pso_ = nil;
    id<MTLComputePipelineState> ocean_fft_final_pso_ = nil;
    id<MTLRenderPipelineState> volumetric_clouds_3d_pso_ = nil;
    id<MTLRenderPipelineState> fluid3d_raymarch_pso_ = nil;
    id<MTLRenderPipelineState> object_vel_pick_pso_ = nil;
    id<MTLRenderPipelineState> object_vel_pick_instanced_pso_ = nil;
    id<MTLComputePipelineState> brdf_lut_pso_ = nil;
    id<MTLComputePipelineState> sky_ibl_bake_pso_ = nil;
    id<MTLComputePipelineState> sky_trans_lut_pso_ = nil;
    id<MTLComputePipelineState> sky_ms_lut_pso_ = nil;
    id<MTLComputePipelineState> sky_aerial_lut_pso_ = nil;
    id<MTLComputePipelineState> sky_ibl_prefilter_pso_ = nil;

    // Wave 7/8 + Issues #59/#71/#73 Metal 3 PSOs & Persistent Pools
    id<MTLComputePipelineState> sparse_gi_gather_pso_ = nil;
    id<MTLComputePipelineState> sparse_gi_bilateral_pso_ = nil;
    GpuSparseSdfHeader sparse_sdf_hdr_{};
    id<MTLBuffer> sparse_brick_table_buf_ = nil;
    id<MTLTexture> sparse_brick_atlas_tex_ = nil;
    id<MTLBuffer> sparse_probes_buf_ = nil;
    id<MTLBuffer> sparse_probe_hash_buf_ = nil;
    id<MTLTexture> sparse_gi_raw_tex_ = nil;

    id<MTLComputePipelineState> visbuf_build_tasks_pso_ = nil;
    id<MTLComputePipelineState> visbuf_clear_pso_ = nil;
    id<MTLComputePipelineState> visbuf_sw_raster_pso_ = nil;
    id<MTLComputePipelineState> visbuf_classify_pso_ = nil;
    id<MTLComputePipelineState> visbuf_shade_pso_ = nil;
    id<MTLRenderPipelineState>  visbuf_hw_pso_ = nil;
    id<MTLRenderPipelineState>  visbuf_depth_resolve_pso_ = nil;
    id<MTLIndirectCommandBuffer> visbuf_hw_icb_ = nil;
    id<MTLBuffer> visbuf_hw_icb_arg_buf_ = nil;
    id<MTLTexture> visbuf_hw_id_tex_ = nil;
    id<MTLTexture> visbuf_resolved_depth_tex_ = nil;
    id<MTLBuffer> visbuf_sw_vis64_buf_ = nil;
    id<MTLBuffer> visbuf_tile_masks_buf_ = nil;
    id<MTLBuffer> visbuf_active_tiles_buf_ = nil;
    id<MTLBuffer> visbuf_pool_verts_buf_ = nil;
    id<MTLBuffer> visbuf_pool_meshlets_buf_ = nil;
    id<MTLBuffer> visbuf_pool_mverts_buf_ = nil;
    id<MTLBuffer> visbuf_pool_mtris_buf_ = nil;
    uint32_t visbuf_pool_verts_count_ = 0u;
    uint32_t visbuf_pool_meshlets_count_ = 0u;
    uint32_t visbuf_pool_mverts_count_ = 0u;
    uint32_t visbuf_pool_mtris_count_ = 0u;
    uint32_t visbuf_pool_stale_erases_ = 0u;
    uint32_t visbuf_pool_compactions_ = 0u;
    std::unordered_map<Uuid7, VisBufPoolAlloc> visbuf_pool_map_;
    bool visbuf_enabled_ = false;
    bool visbuf_tile_classify_enabled_ = true;
    bool visbuf_depth_resolve_enabled_ = true;
    GpuVisBufStats last_visbuf_stats_{};

    // Issue #71: Persistent GPU Scene Buffer + 16 MiB Staging Ring (DX12 parity)
    id<MTLBuffer> gpu_scene_buf_ = nil;
    id<MTLBuffer> gpu_scene_ring_buf_ = nil;
    size_t gpu_scene_ring_head_ = 0u;
    uint32_t gpu_scene_capacity_ = 0u;
    GpuSceneRingStats gpu_scene_stats_{};

    id<MTLComputePipelineState> cloth_predict_pso_ = nil;
    id<MTLComputePipelineState> cloth_solve_pso_ = nil;
    id<MTLComputePipelineState> cloth_apply_pso_ = nil;
    id<MTLComputePipelineState> groom_hair_sim_pso_ = nil;
    id<MTLComputePipelineState> gbuffer_contact_sheet_pso_ = nil;
    id<MTLBuffer> cloth_particles_buf_ = nil;
    id<MTLBuffer> cloth_constraints_buf_ = nil;
    id<MTLBuffer> cloth_corr_buf_ = nil;
    id<MTLBuffer> hair_rest_buf_ = nil;
    id<MTLBuffer> hair_points_buf_ = nil;
    struct ResidentClothGpu {
        id<MTLBuffer> particles = nil;
        id<MTLBuffer> constraints = nil;
        id<MTLBuffer> corr = nil;
        uint32_t np = 0;
        uint32_t nc = 0;
        uint64_t cpu_rev = 0;
        uint64_t gpu_bytes = 0;
    };
    struct ResidentGroomGpu {
        id<MTLBuffer> rest_pts = nil;
        id<MTLBuffer> cur_pts = nil;
        uint32_t total_points = 0;
        uint64_t cpu_rev = 0;
        uint64_t gpu_bytes = 0;
    };
    struct SimDiagShared {
        std::mutex mtx;
        double total_solver_gpu_ms = 0.0;
        double last_solver_gpu_ms = 0.0;
    };
    std::unordered_map<Uuid7, ResidentClothGpu> resident_cloths_;
    std::unordered_map<Uuid7, ResidentGroomGpu> resident_grooms_;
    id<MTLCommandBuffer> last_sim_cb_ = nil;
    mutable std::mutex sim_diag_mutex_;
    GpuClothHairSimDiagnostics sim_diag_{};
    std::shared_ptr<SimDiagShared> sim_diag_shared_ = std::make_shared<SimDiagShared>();
    id<MTLTexture> contact_sheet_tex_ = nil;

    // Issue #68: Persistent Ocean Wave & FFT buffers
    id<MTLBuffer> ocean_wave_buf_ = nil;
    id<MTLBuffer> ocean_fft_h_buf_[2] = {nil, nil};
    id<MTLBuffer> ocean_fft_dx_buf_[2] = {nil, nil};
    id<MTLBuffer> ocean_fft_dy_buf_[2] = {nil, nil};
    id<MTLBuffer> ocean_fft_out_buf_ = nil;
    uint32_t ocean_fft_alloc_n_ = 0u;

    id<MTLComputePipelineState> rt_multi_bounce_pso_ = nil;
    id<MTLComputePipelineState> rt_diffuse_gi_pso_ = nil;
    id<MTLComputePipelineState> rt_refl_ao_pso_ = nil;
    id<MTLComputePipelineState> rt_refl_ao_denoise_pso_ = nil;
    id<MTLComputePipelineState> rt_soft_sun_shadow_pso_ = nil;
    id<MTLComputePipelineState> rt_soft_sun_shadow_denoise_pso_ = nil;
    id<MTLComputePipelineState> rt_restir_di_temporal_pso_ = nil;
    id<MTLComputePipelineState> rt_restir_di_spatial_shade_pso_ = nil;
    id<MTLComputePipelineState> rt_restir_di_denoise_pso_ = nil;
    id<MTLComputePipelineState> rt_direct_resolve_pso_ = nil;
    id<MTLLibrary> rt_diag_library_ = nil;
    id<MTLComputePipelineState> rt_diag_trace_pso_ = nil;
    id<MTLComputePipelineState> rt_diag_multi_bounce_pso_ = nil;
    GpuRtDispatchLimits rt_dispatch_limits_{};
    bool rt_dispatch_limits_explicit_ = false;
    bool rt_diag_enabled_ = false;
    GpuRtDiagnosticQueryCounts last_rt_diag_counts_{};
    id<MTLComputePipelineState> rt_restir_temporal_pso_ = nil;
    id<MTLComputePipelineState> rt_restir_spatial_pso_ = nil;
    id<MTLComputePipelineState> rt_svgf_temporal_pso_ = nil;
    id<MTLComputePipelineState> rt_svgf_atrous_pso_ = nil;
    id<MTLComputePipelineState> rt_copy_gbuf_pso_ = nil;
    id<MTLRenderPipelineState> pbr_opaque_pso_ = nil;
    id<MTLRenderPipelineState> pbr_masked_pso_ = nil;
    id<MTLRenderPipelineState> pbr_indirect_opaque_pso_ = nil;
    id<MTLRenderPipelineState> pbr_indirect_masked_pso_ = nil;
    id<MTLComputePipelineState> indirect_encode_pbr_pso_ = nil;
    id<MTLComputePipelineState> indirect_encode_pbr_phase2_pso_ = nil;
    id<MTLComputePipelineState> rvt_feedback_pso_ = nil;
    id<MTLFunction> meshlet_object_fn_ = nil;
    id<MTLFunction> meshlet_mesh_fn_ = nil;
    id<MTLRenderPipelineState> pbr_translucent_pso_ = nil;
    id<MTLRenderPipelineState> pbr_translucent_rt_pso_ = nil;
    id<MTLRenderPipelineState> pbr_instanced_opaque_pso_ = nil;
    id<MTLRenderPipelineState> pbr_instanced_masked_pso_ = nil;
    id<MTLRenderPipelineState> pbr_instanced_translucent_pso_ = nil;
    id<MTLRenderPipelineState> pbr_instanced_translucent_rt_pso_ = nil;
    id<MTLRenderPipelineState> decal_pso_ = nil;
    id<MTLRenderPipelineState> gtao_pso_ = nil;
    id<MTLRenderPipelineState> gtao_blur_pso_ = nil;
    id<MTLRenderPipelineState> viogi_pso_ = nil;
    id<MTLComputePipelineState> viogi_compute_pso_ = nil;
    id<MTLComputePipelineState> viogi_rt_compute_pso_ = nil;
    id<MTLRenderPipelineState> bloom_thresh_pso_ = nil;
    id<MTLRenderPipelineState> bloom_down_pso_ = nil;
    id<MTLRenderPipelineState> bloom_up_pso_ = nil;
    id<MTLRenderPipelineState> taa_tonemap_pso_ = nil;
    id<MTLRenderPipelineState> tonemap_only_pso_ = nil;
    id<MTLRenderPipelineState> hud_pso_ = nil;
    id<MTLRenderPipelineState> hud_mrt_pso_ = nil;
    id<MTLDepthStencilState> depth_opaque_ = nil;
    id<MTLDepthStencilState> depth_readonly_ = nil;
    id<MTLDepthStencilState> depth_none_ = nil;
    id<MTLDepthStencilState> depth_always_write_ = nil;
    id<MTLSamplerState> linear_sampler_ = nil;
    id<MTLSamplerState> clamp_linear_sampler_ = nil;
    id<MTLSamplerState> clamp_nearest_sampler_ = nil;

    // Transient placement heap + fence (#72)
    id<MTLHeap> transient_heap_ = nil;
    id<MTLFence> transient_fence_ = nil;

    id<MTLTexture> offscreen_color_ = nil;
    id<MTLTexture> depth_tex_ = nil;
    id<MTLTexture> scene_color_copy_tex_ = nil;
    id<MTLTexture> scene_depth_copy_tex_ = nil;
    id<MTLTexture> hiz_tex_ = nil;
    std::vector<id<MTLTexture>> hiz_mip_views_;
    id<MTLTexture> global_sdf_tex_ = nil;
    id<MTLTexture> dummy_sdf_tex_ = nil;
    id<MTLTexture> froxel_scatter_tex_ = nil;
    id<MTLTexture> froxel_accum_tex_ = nil;
    id<MTLTexture> dummy_froxel_tex_ = nil;
    id<MTLTexture> rt_out_tex_ = nil;
    id<MTLTexture> dummy_write_tex_ = nil;
    id<MTLTexture> rt_refl_ao_raw_tex_ = nil;
    id<MTLTexture> rt_refl_ao_hist_[2] = {nil, nil};
    uint32_t rt_refl_ao_idx_ = 0u;
    bool rt_refl_ao_initialized_ = false;
    uint64_t rt_refl_ao_target_gpu_bytes_ = 0u;
    id<MTLTexture> rt_sun_shadow_raw_tex_ = nil;
    id<MTLTexture> rt_sun_shadow_hist_[2] = {nil, nil};
    uint32_t rt_sun_shadow_idx_ = 0u;
    bool rt_sun_shadow_initialized_ = false;
    float rt_sun_tan_half_angle_ = 0.00480f; // tan(0.275 deg) ~= 0.55 deg physical sun disc angular half-radius
    id<MTLTexture> rt_restir_di_res_[2] = {nil, nil};
    id<MTLTexture> rt_restir_di_raw_tex_ = nil;
    id<MTLTexture> rt_restir_di_hist_[2] = {nil, nil};
    uint32_t rt_restir_di_idx_ = 0u;
    bool rt_restir_di_initialized_ = false;
    uint64_t rt_direct_target_gpu_bytes_ = 0u;
    uint32_t rt_res_divisor_ = 2u;
    uint64_t rt_target_gpu_bytes_ = 0u;
    bool last_rt_pass_enabled_ = false;
    uint32_t last_rt_internal_w_ = 0u;
    uint32_t last_rt_internal_h_ = 0u;
    id<MTLTexture> rt_restir_init_rad_ = nil;
    id<MTLTexture> rt_restir_init_meta_ = nil;
    id<MTLTexture> rt_restir_rad_[2] = {nil, nil};
    id<MTLTexture> rt_restir_meta_[2] = {nil, nil};
    uint32_t rt_restir_idx_ = 0;
    bool rt_restir_initialized_ = false;
    id<MTLTexture> rt_hist_tex_[2] = {nil, nil};
    id<MTLTexture> rt_moments_tex_[2] = {nil, nil};
    id<MTLTexture> rt_denoise_tex_[2] = {nil, nil};
    id<MTLTexture> rt_prev_depth_tex_ = nil;
    id<MTLTexture> rt_prev_normal_tex_ = nil;
    id<MTLTexture> motion_vec_tex_ = nil;
    id<MTLTexture> reactive_mask_tex_ = nil;
    id<MTLTexture> object_vel_tex_ = nil;
    id<MTLTexture> actor_id_tex_ = nil;
    bool last_frame_ran_vel_pass_ = false;
    id<MTLTexture> hdr_cloud_tmp_tex_ = nil;
    id<MTLTexture> cloud_noise_3d_tex_ = nil;
    bool cloud_noise_3d_baked_ = false;
    GpuCloudUniforms cloud_u_{};
    id<MTLTexture> fluid_vol_tex_ = nil;
    id<MTLTexture> fluid_vel_tex_[2] = {nil, nil};
    id<MTLTexture> fluid_scalar_tex_[2] = {nil, nil};
    id<MTLTexture> fluid_curl_tex_ = nil;
    id<MTLTexture> fluid_div_tex_ = nil;
    id<MTLTexture> fluid_press_tex_[2] = {nil, nil};
    GpuFluidVolumeUniforms fluid_u_{};
    std::vector<GpuMat4> prev_bone_scratch_;
    id<MTLTexture> upscaled_hdr_tex_ = nil;
    id<MTLFXTemporalScaler> metalfx_scaler_ = nil;
    id<MTLTexture> hdr_color_tex_ = nil;
    id<MTLTexture> normal_rough_tex_ = nil;
    id<MTLTexture> rt_recv_tex_ = nil;
    id<MTLTexture> sun_direct_tex_ = nil;
    id<MTLTexture> hdr_lit_tex_ = nil;
    id<MTLTexture> taa_hist_tex_[2] = {nil, nil};
    id<MTLTexture> gtao_tex_ = nil;
    id<MTLTexture> gtao_blur_tex_ = nil;
    id<MTLTexture> bloom_down_tex_[3] = {nil, nil, nil};
    id<MTLTexture> bloom_up_tex_[2] = {nil, nil};
    id<MTLTexture> shadow_depth_tex_ = nil;
    id<MTLTexture> local_shadow_depth_tex_ = nil;
    id<MTLTexture> point_shadow_cube_tex_ = nil;
    id<MTLTexture> dummy_point_shadow_cube_tex_ = nil;
    id<MTLTexture> probe_sh_tex_[4] = {nil, nil, nil, nil};
    id<MTLTexture> dummy_probe_sh0_tex_ = nil;
    id<MTLTexture> dummy_probe_sh_zero_tex_ = nil;
    id<MTLTexture> vsm_atlas_tex_ = nil;
    id<MTLTexture> dummy_vsm_atlas_tex_ = nil;
    id<MTLTexture> rvt_page_table_tex_ = nil;
    id<MTLTexture> rvt_physical_atlas_tex_ = nil;
    id<MTLTexture> dummy_rvt_pt_tex_ = nil;
    GpuRvtUniforms rvt_u_{};
    id<MTLTexture> white_tex_ = nil;
    id<MTLTexture> font_tex_ = nil;
    id<MTLTexture> sky_ibl_cubemap_ = nil;
    id<MTLTexture> dummy_sky_cubemap_ = nil;
    id<MTLTexture> sky_ibl_mip0_cube_view_ = nil;
    id<MTLTexture> sky_ibl_mip_views_[5] = {nil, nil, nil, nil, nil};
    id<MTLTexture> brdf_lut_tex_ = nil;
    bool brdf_lut_baked_ = false;
    id<MTLTexture> sky_trans_lut_tex_ = nil;
    id<MTLTexture> sky_ms_lut_tex_ = nil;
    id<MTLTexture> sky_aerial_lut_tex_ = nil;
    bool sky_atmo_static_luts_baked_ = false;
    bool sky_aerial_lut_valid_ = false;
    float last_aerial_sun_dir_[4]{};
    float last_aerial_sun_color_[4]{};
    float last_aerial_sky_color_[3]{};
    float last_aerial_cam_pos_[3]{};
    float last_aerial_inv_vp_[16]{};
    bool sky_ibl_valid_ = false;
    float last_ibl_sun_[12] = {};
    uint32_t sky_ibl_frame_ = 0;

    id<MTLBuffer> frame_cb_buf_ = nil;
    id<MTLBuffer> decal_cube_buf_ = nil;
    id<MTLBuffer> exposure_hist_buf_ = nil;
    id<MTLBuffer> exposure_state_buf_ = nil;
    id<MTLBuffer> gi_probes_buf_ = nil;
    id<MTLBuffer> clustered_lights_buf_ = nil;
    id<MTLBuffer> restir_lights_buf_ = nil;
    uint32_t restir_light_count_ = 0u;
    bool restir_lights_explicit_ = false;
    id<MTLBuffer> cluster_grid_buf_ = nil;
    id<MTLBuffer> cluster_indices_buf_ = nil;
    id<MTLIndirectCommandBuffer> indirect_cmd_buf_ = nil;
    id<MTLIndirectCommandBuffer> indirect_cmd_buf_phase2_ = nil;
    id<MTLBuffer> indirect_encode_arg_buf_ = nil;
    id<MTLBuffer> indirect_encode_arg_buf_phase2_ = nil;
    id<MTLBuffer> indirect_vis_cnt_buf_ = nil;
    id<MTLBuffer> rvt_feedback_buf_ = nil;
    bool rvt_feedback_dispatched_ = false;
    id<MTLBuffer> mpc_uniforms_buf_ = nil;
    std::vector<GpuIndirectDrawRecord> indirect_records_scratch_;
    std::vector<GpuIndirectMeshRefGpu> indirect_mesh_refs_scratch_;
    std::vector<GpuDrawUniforms> indirect_uniforms_scratch_;
    std::vector<GpuIndirectTexIndicesGpu> indirect_tex_indices_scratch_;
    std::vector<GpuCustomMaterialParams> indirect_custom_params_scratch_;
    std::vector<uint64_t> indirect_tex_handles_scratch_;
    std::unordered_map<Uuid7, uint32_t> persistent_scene_slots_;
    GpuIndirectStats last_gpu_driven_stats_{};
    id<MTLBuffer> particle_sim_buf_ = nil;
    id<MTLBuffer> vsm_page_req_buf_ = nil;
    id<MTLBuffer> dummy_vsm_page_table_buf_ = nil;
    FVioVirtualShadowMap vsm_;
    std::unordered_map<VsmCasterKey, VsmCasterRecord, VsmCasterKeyHash> vsm_caster_cache_;
    std::vector<uint32_t> vsm_req_scratch_;
    std::vector<FVioVsmDirtyPage> vsm_dirty_pages_;
    uint64_t vsm_gpu_bytes_ = 0;
    uint64_t point_shadow_gpu_bytes_ = 0;
    uint64_t probe_sh_gpu_bytes_ = 0;
    int probe_sh_dims_[3] = {0, 0, 0};
    GpuPointShadowInfo point_shadow_info_{};
    GpuPointShadowFaceMatrices point_shadow_mats_{};
    GpuMpcUniforms mpc_uniforms_{};
    SurfaceCacheGpuUniformsGpu surface_cache_u_{};
    uint64_t vsm_frame_counter_ = 0;
    bool vsm_atlas_initialized_ = false;
    bool csm_cache_valid_[3] = {false, false, false};
    GpuMat4 csm_cache_vp_[3]{};
    uint64_t csm_cache_sig_[3] = {0, 0, 0};
    uint64_t csm_small_cache_sig_[3] = {0, 0, 0};
    std::unordered_set<uint64_t> dedup_caster_keys_;
    std::unordered_set<uint64_t> dedup_small_keys_;
    bool point_shadow_slot_valid_[4] = {false, false, false, false};
    uint64_t point_shadow_slot_sig_[4] = {0, 0, 0, 0};
    float point_shadow_slot_pos_rad_[4][4]{};
    uint32_t rt_svgf_hist_idx_ = 0;
    uint32_t rt_frame_counter_ = 0;
    bool rt_svgf_initialized_ = false;
    uint32_t clustered_light_count_ = 0;
    id<MTLAccelerationStructure> rt_tlas_ = nil;
    id<MTLBuffer> rt_instance_meta_buf_ = nil;
    id<MTLBuffer> rt_instance_geom_buf_ = nil;
    std::vector<id<MTLResource>> rt_bindless_resources_;
    bool rt_tlas_has_masked_ = false;
    id<MTLBuffer> rt_scratch_buf_ = nil;
    uint32_t rt_instance_meta_count_ = 0;
    uint64_t rt_tlas_gpu_bytes_ = 0;
    std::unordered_map<Uuid7, uint64_t> rt_blas_gpu_bytes_;
    std::unordered_map<Uuid7, uint32_t> rt_blas_tri_counts_;
    mutable std::deque<id<MTLCommandBuffer>> pending_rt_refit_cbs_;
    mutable uint64_t rt_refit_completed_cb_count_ = 0u;
    mutable uint64_t rt_refit_error_cb_count_ = 0u;
    size_t rt_refit_scratch_cap_override_ = 0u;
    uint32_t last_blas_refit_op_count_ = 0u;
    uint32_t last_blas_refit_batch_count_ = 0u;
    uint32_t last_blas_refit_overlap_count_ = 0u;
    uint64_t last_blas_refit_scratch_bytes_ = 0u;
    std::unordered_map<RtSubmeshKey, id<MTLAccelerationStructure>, RtSubmeshKeyHash> rt_submesh_blas_cache_;
    std::unordered_map<RtSubmeshKey, uint64_t, RtSubmeshKeyHash> rt_submesh_blas_gpu_bytes_;
    std::unordered_map<Uuid7, uint64_t> texture_gpu_bytes_;
    std::unordered_set<Uuid7> srgb_textures_;
    std::unordered_map<Uuid7, CachedMeshletMesh> meshlet_cache_;
    FVector sdf_bounds_min_ = FVector::ZeroVector;
    FVector sdf_bounds_max_ = FVector::ZeroVector;
    uint64_t sdf_gpu_bytes_ = 0;
    uint32_t hiz_mip_count_ = 1;
    bool has_global_sdf_ = false;
    bool hiz_valid_ = false;
    float render_scale_ = 1.0f;
    bool native_taa_enabled_ = false;
    int render_w_ = 1280;
    int render_h_ = 720;
    std::unordered_map<Uuid7, id<MTLAccelerationStructure>> rt_blas_cache_;
    std::vector<GpuMat4> bone_scratch_;
    std::vector<GpuMorphDelta> delta_scratch_;
    std::vector<GpuMat4> instance_scratch_;
    std::vector<HudVertexGpu> hud_scratch_;

    // Issue #62: Ref-counted BLAKE3 mesh deduplication caches
    struct DedupStaticEntry {
        id<MTLBuffer> vbuf = nil;
        id<MTLBuffer> ibuf = nil;
        uint32_t vcount = 0;
        uint32_t icount = 0;
        bool use_16bit_indices = false;
        uint32_t ref_count = 0;
        uint64_t gpu_bytes = 0;
    };
    struct DedupSkinEntry {
        id<MTLBuffer> base_vbuf = nil;
        id<MTLBuffer> ibuf = nil;
        uint32_t vcount = 0;
        uint32_t icount = 0;
        bool use_16bit_indices = false;
        uint32_t ref_count = 0;
        uint64_t gpu_bytes = 0;
    };
    std::unordered_map<std::string, DedupStaticEntry> dedup_static_cache_;
    std::unordered_map<std::string, DedupSkinEntry> dedup_skin_cache_;
    std::unordered_map<Uuid7, CachedMeshBuffers> mesh_cache_;
    std::unordered_map<Uuid7, CachedSkinnedAsset> skin_asset_cache_;
    std::unordered_map<Uuid7, id<MTLTexture>> texture_cache_;
    std::unordered_map<Uuid7, id<MTLRenderPipelineState>> custom_material_psos_;
    std::unordered_map<size_t, id<MTLRenderPipelineState>> custom_pso_by_src_hash_;
    std::unordered_map<Uuid7, id<MTLRenderPipelineState>> custom_material_indirect_psos_;
    std::unordered_map<size_t, id<MTLRenderPipelineState>> custom_indirect_pso_by_src_hash_;
    std::unordered_map<Uuid7, id<MTLRenderPipelineState>> custom_meshlet_psos_;
    std::unordered_map<size_t, id<MTLRenderPipelineState>> custom_meshlet_pso_by_src_hash_;
    std::string LastInitError() const override { return last_init_error_; }

    std::vector<PassTimingEntry> last_pass_timings_;
    std::string last_init_error_;
    uint64_t target_gpu_bytes_ = 0;
    uint64_t allocated_gpu_bytes_ = 0;
    uint32_t taa_hist_idx_ = 0;
    bool taa_initialized_ = false;
    bool metalfx_history_valid_ = false;
    int width_ = 1280;
    int height_ = 720;
    bool headless_ = true;
    bool initialized_ = false;
    bool is_paravirtual_ = false;
    bool supports_metal3_ = false;
};

} // namespace

GpuDeviceCapabilitySummary ProbeMetalDeviceCapabilities() {
    GpuDeviceCapabilitySummary cap{};
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            cap.device_name = "Unavailable";
            cap.backend_name = "Unavailable";
            cap.available = false;
            return cap;
        }
        NSString* devName = [dev name];
        cap.device_name = devName ? std::string([devName UTF8String]) : "Unknown Metal Device";
        cap.is_paravirtual = (devName &&
            [devName rangeOfString:@"Paravirtual" options:NSCaseInsensitiveSearch].location != NSNotFound);
        if (@available(macOS 13.0, *)) {
            cap.supports_metal3 = [dev supportsFamily:MTLGPUFamilyMetal3] ? true : false;
        }
        {
            const GpuRayTracingCapabilities rt_cap = MetalRHIDevice::ProbeMetalRtCaps(dev, cap.is_paravirtual);
            cap.supports_raytracing_api = rt_cap.api_supported;
            cap.supports_dedicated_raytracing_hardware = rt_cap.HasDedicatedAcceleration();
            cap.raytracing_acceleration_tier = rt_cap.acceleration_tier;
            cap.raytracing_api_name = rt_cap.api_name;
            cap.raytracing_acceleration_reason = rt_cap.acceleration_reason;
        }
        if (@available(macOS 13.0, *)) {
            if (!cap.is_paravirtual && cap.supports_metal3 &&
                [MTLFXTemporalScalerDescriptor class] &&
                [MTLFXTemporalScalerDescriptor supportsDevice:dev]) {
                cap.supports_temporal_upscaler = true;
            }
        }
        cap.supports_indirect_draw = !cap.is_paravirtual && cap.supports_metal3;
        cap.supports_mesh_shaders = !cap.is_paravirtual && cap.supports_metal3;
        cap.supports_visibility_buffer = !cap.is_paravirtual && cap.supports_metal3;
        cap.supports_binary_archive = !cap.is_paravirtual && cap.supports_metal3;
        cap.supports_async_compute = !cap.is_paravirtual && cap.supports_metal3;
        cap.available = true;
        cap.backend_name = (cap.supports_metal3 && !cap.is_paravirtual)
            ? "Metal 3"
            : "Metal 2 (Feature-Gated)";
    }
    return cap;
}

std::unique_ptr<IRHIDevice> CreateMetalRHIDevice() {
    return std::make_unique<MetalRHIDevice>();
}

} // namespace ooo
