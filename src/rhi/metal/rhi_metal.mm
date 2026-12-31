#include "ooovio/rhi_metal.h"
#include "ooovio/vio_font.h"
#include "ooovio/vio_meshlet.h"
#include "ooovio/vio_sdf_gi.h"
#include "ooovio/vio_vsm.h"
#include "ooovio/ddc.h"
#include "ooovio/telemetry.h"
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mach-o/dyld.h>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace ooovio {
namespace {

static const std::string& ResolveMetalCliPath() {
    static std::string s_path = []() -> std::string {
        FILE* fp = popen("xcrun -sdk macosx -f metal 2>/dev/null", "r");
        if (!fp) return {};
        char buf[1024]{};
        std::string out;
        if (fgets(buf, sizeof(buf), fp)) out = buf;
        int rc = pclose(fp);
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
        std::error_code ec;
        if (rc != 0 || out.empty() || !fs::is_regular_file(out, ec)) return {};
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
        ? DerivedDataCache::ComputeKey("metal_lib_v1", msl_source.data(), msl_source.size(), metal3 ? 30u : 24u)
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

    // 2. Offline compile MSL -> .metallib via Xcode metal CLI & store in BLAKE3 DDC for all future runs
    const std::string& metal_bin = ResolveMetalCliPath();
    if (use_ddc && !ddc_key.empty() && !metal_bin.empty()) {
        std::error_code ec;
        const std::string uid = Uuid7::New().ToString();
        fs::path tmp_dir = fs::temp_directory_path(ec);
        if (ec) tmp_dir = "/tmp";
        fs::path in_p = tmp_dir / ("ooovio_msl_" + uid + ".metal");
        fs::path out_p = tmp_dir / ("ooovio_msl_" + uid + ".metallib");
        bool wrote = false;
        {
            std::ofstream ofs(in_p, std::ios::binary | std::ios::trunc);
            if (ofs) {
                ofs.write(msl_source.data(), static_cast<std::streamsize>(msl_source.size()));
                wrote = ofs.good();
            }
        }
        if (wrote) {
            std::string cmd = "\"" + metal_bin + "\" " +
                              (metal3 ? "-std=metal3.0 " : "") +
                              "-ffast-math -w \"" + in_p.string() + "\" -o \"" + out_p.string() + "\" 2>/dev/null";
            int rc = std::system(cmd.c_str());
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

    // 3. Runtime Metal source compilation fallback (works without Xcode CLI)
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeFast;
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
};

struct CachedSkinnedAsset {
    id<MTLBuffer> base_vbuf = nil;
    id<MTLBuffer> ibuf = nil;
    uint32_t vcount = 0;
    uint32_t icount = 0;
    uint64_t gpu_bytes = 0;
    bool use_16bit_indices = false;
};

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
    id<MTLBuffer> vbuf = nil;
    id<MTLBuffer> meshlet_buf = nil;
    id<MTLBuffer> group_buf = nil;
    id<MTLBuffer> meshlet_vert_buf = nil;
    id<MTLBuffer> meshlet_tri_buf = nil;
    id<MTLBuffer> hw_ibuf = nil;
    uint32_t vert_count = 0;
    uint32_t meshlet_count = 0;
    uint32_t group_count = 0;
    uint32_t meshlet_vert_count = 0;
    uint32_t meshlet_tri_count = 0;
    uint64_t gpu_bytes = 0;
    float local_bound_center[3] = {0.f, 0.f, 0.f};
    float local_bound_radius = 0.f;
    std::vector<FVioMeshlet> cpu_meshlets;
};

struct alignas(16) GpuVisBufDrawDescCpu {
    GpuMat4  model;
    float    base_color[4];
    float    mat_params[4];
    uint32_t mesh_offsets[4]; // x=vert_off, y=meshlet_off, z=mvert_off, w=mtri_off
    uint32_t tex_indices[4];  // x=albedo_slot, y=normal_slot, z=mra_slot, w=material_class_id
};

struct alignas(16) GpuVisBufSwTaskCpu {
    uint32_t draw_idx;
    uint32_t local_meshlet_idx;
    uint32_t global_meshlet_idx;
    uint32_t pad;
};

struct alignas(16) GpuVisBufParamsCpu {
    uint32_t width;
    uint32_t height;
    uint32_t sw_task_count;
    uint32_t draw_count;
    uint32_t cluster_light_count;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t flags;
};

struct alignas(16) VisBufHwPushCpu {
    GpuMat4  model;
    uint32_t draw_idx;
    uint32_t local_meshlet_idx;
    uint32_t pad0;
    uint32_t pad1;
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

static std::string DefaultShaderCachePath() {
    if (const char* env_p = std::getenv("OOOVIO_PSO_CACHE_PATH"); env_p && *env_p) {
        return std::string(env_p);
    }
    if (const char* ddc_p = std::getenv("OOOVIO_DDC_DIR"); ddc_p && *ddc_p) {
        return std::string(ddc_p) + "/metal_pso_cache_v1.metallib";
    }
    const char* home = std::getenv("HOME");
    std::string dir = home ? (std::string(home) + "/.cache/ooovio") : "/tmp/ooovio_cache";
    return dir + "/metal_pso_cache_v1.metallib";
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

static std::string LoadMetalShaderSource() {
    std::vector<std::string> candidates;
    if (const char* env_dir = std::getenv("OOOVIO_SHADER_DIR"); env_dir && env_dir[0] != '\0') {
        candidates.push_back(std::string(env_dir) + "/ooovio_metal.metal");
    }
    {
        char exe_buf[4096]{};
        uint32_t exe_sz = sizeof(exe_buf);
        if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
            std::error_code ec;
            fs::path exe_p = fs::weakly_canonical(fs::path(exe_buf), ec);
            if (!ec) {
                candidates.push_back((exe_p.parent_path() / "../Shaders/ooovio_metal.metal").string());
                candidates.push_back((exe_p.parent_path() / "Shaders/ooovio_metal.metal").string());
            }
        }
    }
#ifdef OOOVIO_SOURCE_DIR
    candidates.push_back(std::string(OOOVIO_SOURCE_DIR) + "/src/rhi/metal/shaders/ooovio_metal.metal");
#endif
    candidates.push_back("src/rhi/metal/shaders/ooovio_metal.metal");
    for (const auto& p : candidates) {
        std::ifstream f(p);
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            return ss.str();
        }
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

    GpuDeviceCapabilitySummary GetCapabilitySummary() const override {
        GpuDeviceCapabilitySummary cap{};
        cap.device_name = DeviceName();
        cap.backend_name = (initialized_ && supports_metal3_ && !is_paravirtual_)
            ? "Metal 3"
            : (initialized_ ? "Metal 2 (Feature-Gated)" : "Unavailable");
        cap.available = initialized_ && (device_ != nil);
        cap.is_paravirtual = is_paravirtual_;
        cap.supports_metal3 = supports_metal3_;
        cap.supports_raytracing = SupportsHardwareRayTracing();
        cap.supports_indirect_draw = SupportsIndirectDraw();
        cap.supports_mesh_shaders = SupportsMeshShaders();
        cap.supports_visibility_buffer = SupportsVisibilityBuffer();
        cap.supports_temporal_upscaler = SupportsTemporalUpscaler();
        cap.supports_binary_archive = (binary_archive_ != nil);
        return cap;
    }

    bool Initialize(int width, int height, bool headless, void* native_layer) override {
        @autoreleasepool {
            width_ = std::max(1, width);
            height_ = std::max(1, height);
            headless_ = headless;
            is_paravirtual_ = false;
            supports_metal3_ = false;

            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) {
                Telemetry::Get().EmitLog("LogOoovioMetal", LogSeverity::Error, "MTLCreateSystemDefaultDevice() returned nil");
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
            const char* allow_pv = std::getenv("OOOVIO_ALLOW_PARAVIRTUAL_METAL");
            if (is_paravirtual && !(allow_pv && allow_pv[0] == '1')) {
                Telemetry::Get().EmitLog("LogOoovioMetal", LogSeverity::Warning,
                    "Metal 3 hardware unavailable (Apple Paravirtual VM GPU detected: " +
                    DeviceName() + "); set OOOVIO_ALLOW_PARAVIRTUAL_METAL=1 to force init");
                device_ = nil;
                return false;
            }
            queue_ = [device_ newCommandQueue];
            if (!queue_) return false;

            if (!headless && native_layer) {
                CAMetalLayer* layer = (__bridge CAMetalLayer*)native_layer;
                layer.device = device_;
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                layer.framebufferOnly = NO;
                layer.drawableSize = CGSizeMake(width_, height_);
            }

            // Initialize persistent disk MTLBinaryArchive PSO cache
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

            if (!BuildCoreShaderPipelines()) return false;

            exposure_hist_buf_ = [device_ newBufferWithLength:64u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            if (exposure_hist_buf_) std::memset([exposure_hist_buf_ contents], 0, 64u * sizeof(uint32_t));
            exposure_state_buf_ = [device_ newBufferWithLength:4u * sizeof(float) options:MTLResourceStorageModeShared];
            if (exposure_state_buf_) {
                float init_exp[4] = {1.0f, 0.26f, 1.0f, 0.0f};
                std::memcpy([exposure_state_buf_ contents], init_exp, sizeof(init_exp));
            }
            frame_cb_buf_ = [device_ newBufferWithLength:sizeof(GpuFrameConstants) options:MTLResourceStorageModeShared];
            if (!frame_cb_buf_) return false;

            // Clustered Forward+ light buffers (up to 1024 dynamic lights, 16x9x24 = 3456 clusters)
            clustered_lights_buf_ = [device_ newBufferWithLength:1024u * sizeof(GpuClusteredLight) options:MTLResourceStorageModeShared];
            cluster_grid_buf_ = [device_ newBufferWithLength:3456u * 2u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            cluster_indices_buf_ = [device_ newBufferWithLength:3456u * 32u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            if (cluster_grid_buf_) std::memset([cluster_grid_buf_ contents], 0, 3456u * 2u * sizeof(uint32_t));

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
                indirect_occluded_buf_ = [device_ newBufferWithLength:16384u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                indirect_occluded_cnt_buf_ = [device_ newBufferWithLength:sizeof(uint32_t) * 4u options:MTLResourceStorageModeShared];
                rvt_feedback_buf_ = [device_ newBufferWithLength:256u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                if (rvt_feedback_buf_) std::memset([rvt_feedback_buf_ contents], 0, 256u * sizeof(uint32_t));
            }

            // Physically-Based HDR Sky Cubemap IBL (64x64x6 RGBA16Float, 5 mips) + 64x64 RG16Float GGX BRDF LUT
            {
                MTLTextureDescriptor* cd = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                                 size:64
                                                                                            mipmapped:YES];
                cd.mipmapLevelCount = 5;
                cd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
                cd.storageMode = MTLStorageModePrivate;
                sky_ibl_cubemap_ = [device_ newTextureWithDescriptor:cd];
                allocated_gpu_bytes_ += 262144ULL; // ~256 KB across 6 faces * 5 mips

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
            }

            // 3D Froxel Volumetric Fog textures (128x72x48 RGBA16Float) + 1x1x1 identity fallback
            {
                MTLTextureDescriptor* fd = [[MTLTextureDescriptor alloc] init];
                fd.textureType = MTLTextureType3D;
                fd.pixelFormat = MTLPixelFormatRGBA16Float;
                fd.width = 128; fd.height = 72; fd.depth = 48;
                fd.mipmapLevelCount = 1;
                fd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                fd.storageMode = MTLStorageModePrivate;
                froxel_scatter_tex_ = [device_ newTextureWithDescriptor:fd];
                froxel_accum_tex_ = [device_ newTextureWithDescriptor:fd];
                allocated_gpu_bytes_ += 2ULL * 128ULL * 72ULL * 48ULL * 8ULL;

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
                    [initCb commit];
                    [initCb waitUntilCompleted];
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

            // Samplers
            MTLSamplerDescriptor* lsd = [[MTLSamplerDescriptor alloc] init];
            lsd.minFilter = MTLSamplerMinMagFilterLinear;
            lsd.magFilter = MTLSamplerMinMagFilterLinear;
            lsd.mipFilter = MTLSamplerMipFilterLinear;
            lsd.maxAnisotropy = 4;
            lsd.sAddressMode = MTLSamplerAddressModeRepeat;
            lsd.tAddressMode = MTLSamplerAddressModeRepeat;
            linear_sampler_ = [device_ newSamplerStateWithDescriptor:lsd];

            MTLSamplerDescriptor* nsd = [[MTLSamplerDescriptor alloc] init];
            nsd.minFilter = MTLSamplerMinMagFilterNearest;
            nsd.magFilter = MTLSamplerMinMagFilterNearest;
            nearest_sampler_ = [device_ newSamplerStateWithDescriptor:nsd];

            MTLSamplerDescriptor* clsd = [[MTLSamplerDescriptor alloc] init];
            clsd.minFilter = MTLSamplerMinMagFilterLinear;
            clsd.magFilter = MTLSamplerMinMagFilterLinear;
            clsd.sAddressMode = MTLSamplerAddressModeClampToEdge;
            clsd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            clamp_linear_sampler_ = [device_ newSamplerStateWithDescriptor:clsd];

            MTLSamplerDescriptor* cnsd = [[MTLSamplerDescriptor alloc] init];
            cnsd.minFilter = MTLSamplerMinMagFilterNearest;
            cnsd.magFilter = MTLSamplerMinMagFilterNearest;
            cnsd.sAddressMode = MTLSamplerAddressModeClampToEdge;
            cnsd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            clamp_nearest_sampler_ = [device_ newSamplerStateWithDescriptor:cnsd];

            // Default 1x1 white texture
            uint8_t white[4] = {255, 255, 255, 255};
            MTLTextureDescriptor* wtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                           width:1 height:1 mipmapped:NO];
            white_tex_ = [device_ newTextureWithDescriptor:wtd];
            [white_tex_ replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:white bytesPerRow:4];

            // Default 1x1x1 dummy 3D SDF texture (+10000 cm open space)
            {
                MTLTextureDescriptor* sd3 = [[MTLTextureDescriptor alloc] init];
                sd3.textureType = MTLTextureType3D;
                sd3.pixelFormat = MTLPixelFormatR32Float;
                sd3.width = 1; sd3.height = 1; sd3.depth = 1;
                sd3.mipmapLevelCount = 1;
                sd3.usage = MTLTextureUsageShaderRead;
                sd3.storageMode = MTLStorageModeShared;
                dummy_sdf_tex_ = [device_ newTextureWithDescriptor:sd3];
                float open_d = 10000.0f;
                [dummy_sdf_tex_ replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1)
                                  mipmapLevel:0 slice:0
                                    withBytes:&open_d bytesPerRow:sizeof(float) bytesPerImage:sizeof(float)];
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
            Telemetry::Get().EmitLog("LogOoovioMetal", LogSeverity::Display,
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
            @autoreleasepool { CreateTargets(width_, height_); }
        }
    }

    void Shutdown() override {
        @autoreleasepool {
            FlushShaderCache();
            mesh_cache_.clear();
            skin_asset_cache_.clear();
            meshlet_cache_.clear();
            texture_cache_.clear();
            texture_gpu_bytes_.clear();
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
            indirect_custom_params_buf_ = nil;
            last_pass_timings_.clear();
            bone_ring_buf_ = nil;
            delta_ring_buf_ = nil;
            instance_ring_buf_ = nil;
            hud_ring_buf_ = nil;
            decal_cube_buf_ = nil;
            exposure_hist_buf_ = nil;
            exposure_state_buf_ = nil;
            gi_probes_buf_ = nil;
            clustered_lights_buf_ = nil;
            cluster_grid_buf_ = nil;
            cluster_indices_buf_ = nil;
            indirect_cmd_buf_ = nil;
            indirect_cmd_buf_phase2_ = nil;
            indirect_arg_buf_ = nil;
            indirect_encode_arg_buf_ = nil;
            indirect_encode_arg_buf_phase2_ = nil;
            indirect_vis_cnt_buf_ = nil;
            indirect_occluded_buf_ = nil;
            indirect_occluded_cnt_buf_ = nil;
            indirect_records_buf_ = nil;
            indirect_mesh_refs_buf_ = nil;
            indirect_uniforms_buf_ = nil;
            indirect_tex_arg_buf_ = nil;
            indirect_tex_indices_buf_ = nil;
            indirect_scene_args_buf_ = nil;
            indirect_counts_buf_ = nil;
            pbr_indirect_opaque_pso_ = nil;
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
            sparse_brick_pool_buf_ = nil;
            sparse_probes_buf_ = nil;
            sparse_probe_hash_buf_ = nil;
            sparse_gi_raw_tex_ = nil;
            visbuf_clear_pso_ = nil;
            visbuf_sw_raster_pso_ = nil;
            visbuf_classify_pso_ = nil;
            visbuf_shade_pso_ = nil;
            visbuf_hw_pso_ = nil;
            visbuf_depth_resolve_pso_ = nil;
            visbuf_hw_id_tex_ = nil;
            visbuf_resolved_depth_tex_ = nil;
            visbuf_sw_depth_buf_ = nil;
            visbuf_sw_vis_buf_ = nil;
            visbuf_tile_masks_buf_ = nil;
            visbuf_tex_arg_buf_ = nil;
            visbuf_stats_buf_ = nil;
            visbuf_draws_buf_ = nil;
            visbuf_sw_tasks_buf_ = nil;
            visbuf_all_verts_buf_ = nil;
            visbuf_all_meshlets_buf_ = nil;
            visbuf_all_mverts_buf_ = nil;
            visbuf_all_mtris_buf_ = nil;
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
            contact_sheet_tex_ = nil;
            vsm_page_req_buf_ = nil;
            vsm_page_table_buf_ = nil;
            dummy_vsm_page_table_buf_ = nil;
            vsm_atlas_tex_ = nil;
            dummy_vsm_atlas_tex_ = nil;
            vsm_atlas_initialized_ = false;
            vsm_gpu_bytes_ = 0;
            vsm_frame_counter_ = 0;
            vsm_req_scratch_.clear();
            vsm_dirty_pages_.clear();
            rt_tlas_ = nil;
            rt_tlas_gpu_bytes_ = 0;
            rt_blas_gpu_bytes_.clear();
            frame_cb_buf_ = nil;
            shadow_depth_tex_ = nil;
            local_shadow_depth_tex_ = nil;
            point_shadow_cube_tex_ = nil;
            dummy_point_shadow_cube_tex_ = nil;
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
            global_sdf_tex_ = nil;
            dummy_sdf_tex_ = nil;
            froxel_scatter_tex_ = nil;
            froxel_accum_tex_ = nil;
            dummy_froxel_tex_ = nil;
            rt_out_tex_ = nil;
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
            prev_bone_ring_buf_ = nil;
            upscaled_hdr_tex_ = nil;
            metalfx_scaler_ = nil;
            hdr_color_tex_ = nil;
            normal_rough_tex_ = nil;
            hdr_lit_tex_ = nil;
            taa_hist_tex_[0] = nil;
            taa_hist_tex_[1] = nil;
            gtao_tex_ = nil;
            gtao_blur_tex_ = nil;
            for (int i = 0; i < 3; ++i) bloom_down_tex_[i] = nil;
            for (int i = 0; i < 2; ++i) bloom_up_tex_[i] = nil;
            white_tex_ = nil;
            font_tex_ = nil;
            sky_ibl_cubemap_ = nil;
            brdf_lut_tex_ = nil;
            brdf_lut_baked_ = false;
            sky_ibl_valid_ = false;
            sky_ibl_frame_ = 0;
            brdf_lut_pso_ = nil;
            sky_ibl_bake_pso_ = nil;
            sky_ibl_prefilter_pso_ = nil;
            skin_pso_ = nil;
            meshlet_cull_pso_ = nil;
            meshlet_cull_compact_pso_ = nil;
            meshlet_vis_ids_pool_.clear();
            meshlet_vis_args_pool_.clear();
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
            rt_restir_temporal_pso_ = nil;
            rt_restir_spatial_pso_ = nil;
            rt_svgf_temporal_pso_ = nil;
            rt_svgf_atrous_pso_ = nil;
            rt_copy_gbuf_pso_ = nil;
            vsm_mark_pso_ = nil;
            vsm_page_pso_ = nil;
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
            ocean_fft_pass_pso_ = nil;
            ocean_fft_final_pso_ = nil;
            volumetric_clouds_3d_pso_ = nil;
            fluid3d_raymarch_pso_ = nil;
            object_vel_pick_pso_ = nil;
            meshlet_pbr_pso_ = nil;
            depth_always_write_ = nil;
            binary_archive_ = nil;
            binary_archive_dirty_ = false;
            is_paravirtual_ = false;
            supports_metal3_ = false;
            clustered_light_count_ = 0;
            has_global_sdf_ = false;
            hiz_valid_ = false;
            hiz_mip_count_ = 1;
            sky_pso_ = nil;
            shadow_pso_ = nil;
            shadow_masked_pso_ = nil;
            local_shadow_pso_ = nil;
            local_shadow_masked_pso_ = nil;
            point_shadow_pso_ = nil;
            point_shadow_masked_pso_ = nil;
            pbr_opaque_pso_ = nil;
            pbr_translucent_pso_ = nil;
            pbr_instanced_opaque_pso_ = nil;
            pbr_instanced_translucent_pso_ = nil;
            decal_pso_ = nil;
            gtao_pso_ = nil;
            gtao_blur_pso_ = nil;
            viogi_pso_ = nil;
            bloom_thresh_pso_ = nil;
            bloom_down_pso_ = nil;
            bloom_up_pso_ = nil;
            taa_tonemap_pso_ = nil;
            hud_pso_ = nil;
            clamp_linear_sampler_ = nil;
            clamp_nearest_sampler_ = nil;
            library_ = nil;
            queue_ = nil;
            device_ = nil;
            target_gpu_bytes_ = 0;
            allocated_gpu_bytes_ = 0;
            taa_initialized_ = false;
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
                Telemetry::Get().EmitLog("LogOoovioMetal", LogSeverity::Warning, "Custom material MSL compile failed: " + msg);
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
            if (translucent) {
                d.colorAttachments[0].blendingEnabled = YES;
                d.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
                d.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
                d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                d.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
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
                    md.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                    md.maxTotalThreadsPerObjectThreadgroup = 32;
                    md.maxTotalThreadsPerMeshThreadgroup = 64;
                    NSError* merr = nil;
                    meshlet_custom_pso = [device_ newRenderPipelineStateWithMeshDescriptor:md
                                                                                   options:MTLPipelineOptionNone
                                                                                reflection:nil
                                                                                     error:&merr];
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
            return BuildCoreShaderPipelines();
        }
    }

    double LastFrameGpuMs() const override { return last_frame_gpu_ms_; }

    std::vector<GpuMemoryEntry> GetGpuMemoryBreakdown() const override {
        std::vector<GpuMemoryEntry> out;
        out.reserve(mesh_cache_.size() + skin_asset_cache_.size() + texture_gpu_bytes_.size() + meshlet_cache_.size() + 4);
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
        return true;
    }

    bool SupportsIndirectDraw() const override {
        return initialized_ && !is_paravirtual_ && supports_metal3_ &&
               indirect_cmd_buf_ != nil && indirect_cull_pso_ != nil;
    }

    GpuIndirectStats LastGpuDrivenStats() const override {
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
            if (frame_cb_buf_) std::memcpy([frame_cb_buf_ contents], &frame, sizeof(frame));
            uint32_t zero = 0u;
            std::memcpy([indirect_vis_cnt_buf_ contents], &zero, sizeof(uint32_t));

            IndirectCullUniformsGpu cu{};
            ExtractFrustumPlanesFromVP(frame.view_proj, cu.frustum_planes);
            cu.record_count = cnt;
            cu.hiz_enabled = hiz_valid_ ? 1u : 0u;

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit resetCommandsInBuffer:indirect_cmd_buf_ withRange:NSMakeRange(0, cnt)];
            [blit endEncoding];

            if (!indirect_arg_buf_ && library_ && indirect_cmd_buf_) {
                id<MTLFunction> cullFn = [library_ newFunctionWithName:@"indirect_draw_cull_kernel"];
                if (cullFn) {
                    id<MTLArgumentEncoder> enc = [cullFn newArgumentEncoderWithBufferIndex:4];
                    if (enc) {
                        indirect_arg_buf_ = [device_ newBufferWithLength:enc.encodedLength options:MTLResourceStorageModeShared];
                        if (indirect_arg_buf_) {
                            [enc setArgumentBuffer:indirect_arg_buf_ offset:0];
                            [enc setIndirectCommandBuffer:indirect_cmd_buf_ atIndex:0];
                        }
                    }
                }
            }
            if (!indirect_arg_buf_) return false;

            id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
            [cenc setComputePipelineState:indirect_cull_pso_];
            [cenc setBuffer:recBuf offset:0 atIndex:0];
            [cenc setBytes:&cu length:sizeof(cu) atIndex:1];
            [cenc setBuffer:frame_cb_buf_ offset:0 atIndex:2];
            [cenc setBuffer:indirect_vis_cnt_buf_ offset:0 atIndex:3];
            [cenc setBuffer:indirect_arg_buf_ offset:0 atIndex:4];
            [cenc useResource:indirect_cmd_buf_ usage:MTLResourceUsageWrite];
            NSUInteger tg = std::min<NSUInteger>(indirect_cull_pso_.maxTotalThreadsPerThreadgroup, 64);
            [cenc dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [cenc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError && cb.error) {
                std::fprintf(stderr, "LogOoovioMetal: Error: Metal command buffer error: %s\n",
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
            @autoreleasepool { CreateTargets(width_, height_); }
        }
    }

    float GetRenderScale() const override { return render_scale_; }

    std::vector<PassTimingEntry> LastPassTimings() const override {
        return last_pass_timings_;
    }

    uint64_t AllocatedGpuBytes() const override { return allocated_gpu_bytes_; }

    bool SupportsHardwareRayTracing() const override {
        if (!initialized_ || !device_ || is_paravirtual_) return false;
        if (@available(macOS 12.0, *)) {
            return [device_ supportsRaytracing] ? true : false;
        }
        return false;
    }

    bool BuildRayTracingBLAS(const Uuid7& mesh_id) override {
        if (!SupportsHardwareRayTracing()) return false;
        auto it = mesh_cache_.find(mesh_id);
        if (it == mesh_cache_.end() || !it->second.vbuf || !it->second.ibuf || it->second.icount < 3) return false;
        if (@available(macOS 12.0, *)) {
            @autoreleasepool {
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
                id<MTLBuffer> scratch = [device_ newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 256u)
                                                             options:MTLResourceStorageModePrivate];
                if (!as || !scratch) return false;

                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
                [enc buildAccelerationStructure:as descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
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

    bool RefitRayTracingBLAS(const Uuid7& mesh_id) override {
        if (!SupportsHardwareRayTracing()) return false;
        auto mit = mesh_cache_.find(mesh_id);
        if (mit == mesh_cache_.end() || !mit->second.vbuf || !mit->second.ibuf || mit->second.icount < 3) return false;
        auto bit = rt_blas_cache_.find(mesh_id);
        const uint32_t tri_cnt = mit->second.icount / 3u;
        auto tit = rt_blas_tri_counts_.find(mesh_id);
        if (bit == rt_blas_cache_.end() || !bit->second || tit == rt_blas_tri_counts_.end() || tit->second != tri_cnt) {
            return BuildRayTracingBLAS(mesh_id);
        }
        if (@available(macOS 12.0, *)) {
            @autoreleasepool {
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
                NSUInteger scratch_len = std::max<NSUInteger>(sizes.refitScratchBufferSize, 256u);
                id<MTLBuffer> scratch = [device_ newBufferWithLength:scratch_len options:MTLResourceStorageModePrivate];
                if (!scratch) return false;

                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
                [enc refitAccelerationStructure:bit->second
                                     descriptor:desc
                                    destination:bit->second
                                  scratchBuffer:scratch
                            scratchBufferOffset:0];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                return true;
            }
        }
        return false;
    }

    bool BuildRayTracingTLAS(const std::vector<RtInstanceDesc>& instances) override {
        if (!SupportsHardwareRayTracing() || instances.empty()) return false;
        if (@available(macOS 12.0, *)) {
            @autoreleasepool {
                NSMutableArray<id<MTLAccelerationStructure>>* blasList = [NSMutableArray array];
                std::unordered_map<Uuid7, uint32_t> blasIndexById;
                std::vector<MTLAccelerationStructureInstanceDescriptor> descs;
                std::vector<GpuRtInstanceMeta> metas;
                descs.reserve(instances.size());
                metas.reserve(instances.size());

                for (const auto& inst : instances) {
                    if (rt_blas_cache_.find(inst.mesh_id) == rt_blas_cache_.end()) {
                        BuildRayTracingBLAS(inst.mesh_id);
                    }
                    auto bit = rt_blas_cache_.find(inst.mesh_id);
                    if (bit == rt_blas_cache_.end() || !bit->second) continue;
                    uint32_t bidx = 0;
                    auto iit = blasIndexById.find(inst.mesh_id);
                    if (iit == blasIndexById.end()) {
                        bidx = static_cast<uint32_t>(blasList.count);
                        [blasList addObject:bit->second];
                        blasIndexById[inst.mesh_id] = bidx;
                    } else {
                        bidx = iit->second;
                    }
                    MTLAccelerationStructureInstanceDescriptor d{};
                    d.options = MTLAccelerationStructureInstanceOptionOpaque;
                    d.mask = inst.mask;
                    d.intersectionFunctionTableOffset = 0;
                    d.accelerationStructureIndex = bidx;
                    // MTLPackedFloat4x3: 4 columns of 3 floats (matches column-major GpuMat4!)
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
                }
                if (descs.empty() || blasList.count == 0) return false;

                rt_instance_meta_buf_ = [device_ newBufferWithBytes:metas.data()
                                                             length:metas.size() * sizeof(GpuRtInstanceMeta)
                                                            options:MTLResourceStorageModeShared];
                rt_instance_meta_count_ = static_cast<uint32_t>(metas.size());

                id<MTLBuffer> instBuf = [device_ newBufferWithBytes:descs.data()
                                                             length:descs.size() * sizeof(MTLAccelerationStructureInstanceDescriptor)
                                                            options:MTLResourceStorageModeShared];
                MTLInstanceAccelerationStructureDescriptor* tdesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
                tdesc.instancedAccelerationStructures = blasList;
                tdesc.instanceCount = descs.size();
                tdesc.instanceDescriptorBuffer = instBuf;

                MTLAccelerationStructureSizes sizes = [device_ accelerationStructureSizesWithDescriptor:tdesc];
                id<MTLAccelerationStructure> tlas = [device_ newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                id<MTLBuffer> scratch = [device_ newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 256u)
                                                             options:MTLResourceStorageModePrivate];
                if (!tlas || !scratch) return false;

                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
                [enc buildAccelerationStructure:tlas descriptor:tdesc scratchBuffer:scratch scratchBufferOffset:0];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                allocated_gpu_bytes_ -= rt_tlas_gpu_bytes_;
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
        if (rx <= 0 || ry <= 0 || rz <= 0 || sdf.Voxels().size() < static_cast<size_t>(rx * ry * rz)) return false;
        @autoreleasepool {
            MTLTextureDescriptor* d = [[MTLTextureDescriptor alloc] init];
            d.textureType = MTLTextureType3D;
            d.pixelFormat = MTLPixelFormatR32Float;
            d.width = static_cast<NSUInteger>(rx);
            d.height = static_cast<NSUInteger>(ry);
            d.depth = static_cast<NSUInteger>(rz);
            d.mipmapLevelCount = 1;
            d.usage = MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModeShared;
            id<MTLTexture> tex = [device_ newTextureWithDescriptor:d];
            if (!tex) return false;
            const NSUInteger row_bytes = static_cast<NSUInteger>(rx) * sizeof(float);
            const NSUInteger slice_bytes = row_bytes * static_cast<NSUInteger>(ry);
            [tex replaceRegion:MTLRegionMake3D(0, 0, 0, static_cast<NSUInteger>(rx), static_cast<NSUInteger>(ry), static_cast<NSUInteger>(rz))
                   mipmapLevel:0 slice:0
                     withBytes:sdf.Voxels().data()
                   bytesPerRow:row_bytes
                 bytesPerImage:slice_bytes];
            allocated_gpu_bytes_ -= sdf_gpu_bytes_;
            sdf_gpu_bytes_ = static_cast<uint64_t>(rx) * static_cast<uint64_t>(ry) * static_cast<uint64_t>(rz) * sizeof(float);
            allocated_gpu_bytes_ += sdf_gpu_bytes_;
            global_sdf_tex_ = tex;
            sdf_bounds_min_ = sdf.BoundsMin();
            sdf_bounds_max_ = sdf.BoundsMax();
            has_global_sdf_ = true;
            return true;
        }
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
            const bool need_alloc = (!probe_sh_tex_[0] ||
                                     probe_sh_dims_[0] != nx || probe_sh_dims_[1] != ny || probe_sh_dims_[2] != nz);
            if (need_alloc) {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, probe_sh_gpu_bytes_);
                probe_sh_gpu_bytes_ = 0;
                MTLTextureDescriptor* d = [[MTLTextureDescriptor alloc] init];
                d.textureType = MTLTextureType3D;
                d.pixelFormat = MTLPixelFormatRGBA16Float;
                d.width = static_cast<NSUInteger>(nx);
                d.height = static_cast<NSUInteger>(ny);
                d.depth = static_cast<NSUInteger>(nz);
                d.mipmapLevelCount = 1;
                d.usage = MTLTextureUsageShaderRead;
                d.storageMode = MTLStorageModeShared;
                for (int b = 0; b < 4; ++b) {
                    probe_sh_tex_[b] = [device_ newTextureWithDescriptor:d];
                    if (!probe_sh_tex_[b]) return false;
                }
                probe_sh_dims_[0] = nx;
                probe_sh_dims_[1] = ny;
                probe_sh_dims_[2] = nz;
                probe_sh_gpu_bytes_ = static_cast<uint64_t>(total) * 8ULL * 4ULL;
                allocated_gpu_bytes_ += probe_sh_gpu_bytes_;
            }

            std::vector<__fp16> band_buf(total * 4u);
            const NSUInteger row_bytes = static_cast<NSUInteger>(nx) * 8u;
            const NSUInteger slice_bytes = row_bytes * static_cast<NSUInteger>(ny);
            const MTLRegion region = MTLRegionMake3D(0, 0, 0,
                                                     static_cast<NSUInteger>(nx),
                                                     static_cast<NSUInteger>(ny),
                                                     static_cast<NSUInteger>(nz));
            for (int b = 0; b < 4; ++b) {
                for (size_t i = 0; i < total; ++i) {
                    const auto& sh = probes[i].sh[b];
                    band_buf[i * 4u + 0u] = static_cast<__fp16>(sh[0]);
                    band_buf[i * 4u + 1u] = static_cast<__fp16>(sh[1]);
                    band_buf[i * 4u + 2u] = static_cast<__fp16>(sh[2]);
                    band_buf[i * 4u + 3u] = static_cast<__fp16>(sh[3]);
                }
                [probe_sh_tex_[b] replaceRegion:region
                                    mipmapLevel:0 slice:0
                                      withBytes:band_buf.data()
                                    bytesPerRow:row_bytes
                                  bytesPerImage:slice_bytes];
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
            if (!gi_probes_buf_ || gi_probes_buf_.length < bytes) {
                gi_probes_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            }
            if (!gi_probes_buf_) return false;
            if (frame_cb_buf_) std::memcpy([frame_cb_buf_ contents], &frame, sizeof(frame));

            SdfGiUniformsGpu gi_u{};
            gi_u.bounds_min[0] = static_cast<float>(sdf_bounds_min_.X);
            gi_u.bounds_min[1] = static_cast<float>(sdf_bounds_min_.Y);
            gi_u.bounds_min[2] = static_cast<float>(sdf_bounds_min_.Z);
            gi_u.bounds_min[3] = has_global_sdf_ ? 1.0f : 0.0f;
            gi_u.bounds_max[0] = static_cast<float>(sdf_bounds_max_.X);
            gi_u.bounds_max[1] = static_cast<float>(sdf_bounds_max_.Y);
            gi_u.bounds_max[2] = static_cast<float>(sdf_bounds_max_.Z);
            gi_u.bounds_max[3] = 0.0f;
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
            [cenc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
            [cenc setBytes:&gi_u length:sizeof(gi_u) atIndex:1];
            [cenc setTexture:(global_sdf_tex_ ? global_sdf_tex_ : dummy_sdf_tex_) atIndex:0];
            [cenc setSamplerState:clamp_linear_sampler_ atIndex:0];
            [cenc setBuffer:gi_probes_buf_ offset:0 atIndex:2];
            NSUInteger tg = std::min<NSUInteger>(sdf_gi_probe_pso_.maxTotalThreadsPerThreadgroup, 64);
            [cenc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [cenc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError && cb.error) {
                std::fprintf(stderr, "LogOoovioMetal: Error: Metal command buffer error: %s\n",
                             cb.error.localizedDescription ? cb.error.localizedDescription.UTF8String : "unknown");
            }

            std::vector<FVioSHIrradiance> gpu_probes(total);
            std::memcpy(gpu_probes.data(), [gi_probes_buf_ contents], bytes);
            UploadSurfaceCacheProbes(bounds_min, bounds_max, nx, ny, nz, gpu_probes, 0.85f);
            if (out_probes) {
                *out_probes = std::move(gpu_probes);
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

    static uint64_t HashMeshPayload(const void* vdata, size_t vbytes, const void* idata, size_t ibytes) {
        auto fnv = [](uint64_t h, const uint8_t* p, size_t n) -> uint64_t {
            if (!p || n == 0) return h;
            if (n <= 8192u) {
                for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ULL;
                return h;
            }
            for (size_t i = 0; i < 2048u; ++i) h = (h ^ p[i]) * 1099511628211ULL;
            const size_t step = (n - 256u) / 16u;
            for (size_t s = 0; s < 16u; ++s) {
                const size_t off = std::min(s * step, n - 256u);
                for (size_t j = 0; j < 256u; ++j) h = (h ^ p[off + j]) * 1099511628211ULL;
            }
            for (size_t i = n - 2048u; i < n; ++i) h = (h ^ p[i]) * 1099511628211ULL;
            return h;
        };
        uint64_t h = 14695981039346656037ULL;
        h = (h ^ static_cast<uint64_t>(vbytes)) * 1099511628211ULL;
        h = (h ^ static_cast<uint64_t>(ibytes)) * 1099511628211ULL;
        h = fnv(h, static_cast<const uint8_t*>(vdata), vbytes);
        h = fnv(h, static_cast<const uint8_t*>(idata), ibytes);
        return h;
    }

    // Upload buffers >= 64 KB into MTLResourceStorageModePrivate via transient blit staging to slash CPU RSS
    id<MTLBuffer> MakeGpuBuffer(const void* data, size_t bytes) {
        if (!data || bytes == 0u) return nil;
        if (bytes < 65536u) {
            return [device_ newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        }
        id<MTLBuffer> dst = [device_ newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!dst) return [device_ newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> staging = [device_ newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        if (!staging) return nil;
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return dst;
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
            allocated_gpu_bytes_ -= entry.gpu_bytes;
            size_t vb_sz = verts.size() * sizeof(GpuVertex);
            size_t mb_sz = mm.meshlets.size() * sizeof(FVioMeshlet);
            size_t gb_sz = std::max<size_t>(1, mm.groups.size()) * sizeof(FVioMeshletGroup);
            size_t mv_sz = std::max<size_t>(1, mm.meshlet_vertices.size()) * sizeof(uint32_t);
            size_t mt_sz = std::max<size_t>(1, mm.meshlet_triangles.size()) * sizeof(uint8_t);
            std::vector<uint32_t> hw_indices;
            hw_indices.reserve(mm.meshlet_triangles.size());
            for (const auto& m : mm.meshlets) {
                for (uint32_t t = 0; t < m.triangle_count; ++t) {
                    const uint32_t tb = m.triangle_offset + t * 3u;
                    if (tb + 2u >= mm.meshlet_triangles.size()) break;
                    const uint32_t v0 = m.vertex_offset + mm.meshlet_triangles[tb + 0u];
                    const uint32_t v1 = m.vertex_offset + mm.meshlet_triangles[tb + 1u];
                    const uint32_t v2 = m.vertex_offset + mm.meshlet_triangles[tb + 2u];
                    hw_indices.push_back(v0 < mm.meshlet_vertices.size() ? mm.meshlet_vertices[v0] : 0u);
                    hw_indices.push_back(v1 < mm.meshlet_vertices.size() ? mm.meshlet_vertices[v1] : 0u);
                    hw_indices.push_back(v2 < mm.meshlet_vertices.size() ? mm.meshlet_vertices[v2] : 0u);
                }
            }
            if (hw_indices.empty()) hw_indices.resize(3u, 0u);
            size_t hi_sz = hw_indices.size() * sizeof(uint32_t);
            FVioMeshletGroup dummy_grp{};
            entry.vbuf = MakeGpuBuffer(verts.data(), vb_sz);
            entry.meshlet_buf = MakeGpuBuffer(mm.meshlets.data(), mb_sz);
            entry.group_buf = MakeGpuBuffer(mm.groups.empty() ? &dummy_grp : mm.groups.data(), gb_sz);
            entry.meshlet_vert_buf = MakeGpuBuffer(mm.meshlet_vertices.data(), mv_sz);
            entry.meshlet_tri_buf = MakeGpuBuffer(mm.meshlet_triangles.data(), mt_sz);
            entry.hw_ibuf = MakeGpuBuffer(hw_indices.data(), hi_sz);
            entry.vert_count = static_cast<uint32_t>(nv);
            entry.meshlet_count = static_cast<uint32_t>(mm.meshlets.size());
            entry.group_count = static_cast<uint32_t>(mm.groups.size());
            entry.meshlet_vert_count = static_cast<uint32_t>(mm.meshlet_vertices.size());
            entry.meshlet_tri_count = static_cast<uint32_t>(mm.meshlet_triangles.size());
            entry.cpu_meshlets = mm.meshlets;
            entry.gpu_bytes = vb_sz + mb_sz + gb_sz + mv_sz + mt_sz + hi_sz;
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
            allocated_gpu_bytes_ += entry.gpu_bytes;
            return entry.vbuf != nil && entry.meshlet_buf != nil;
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
            allocated_gpu_bytes_ -= entry.gpu_bytes;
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
            const uint64_t payload_hash = HashMeshPayload(vertices, vbytes, idx_ptr, ibytes);
            auto dit = dedup_static_cache_.find(payload_hash);
            if (dit != dedup_static_cache_.end() &&
                dit->second.vcount == vertex_count && dit->second.icount == index_count &&
                dit->second.use_16bit_indices == use16 &&
                dit->second.vbuf && dit->second.ibuf) {
                entry.vbuf = dit->second.vbuf;
                entry.ibuf = dit->second.ibuf;
                entry.vcount = vertex_count;
                entry.icount = index_count;
                entry.revision = revision;
                entry.use_16bit_indices = use16;
                entry.is_skinned_inst = false;
                entry.gpu_bytes = 0u; // Deduplicated shared GPU allocation (already accounted once)
                return true;
            }
            if (vbytes + ibytes >= 65536u) {
                id<MTLBuffer> dv = [device_ newBufferWithLength:vbytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> di = [device_ newBufferWithLength:ibytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> sv = [device_ newBufferWithBytes:vertices length:vbytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> si = [device_ newBufferWithBytes:idx_ptr length:ibytes options:MTLResourceStorageModeShared];
                if (dv && di && sv && si) {
                    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:sv sourceOffset:0 toBuffer:dv destinationOffset:0 size:vbytes];
                    [blit copyFromBuffer:si sourceOffset:0 toBuffer:di destinationOffset:0 size:ibytes];
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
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
            entry.gpu_bytes = vbytes + ibytes;
            allocated_gpu_bytes_ += entry.gpu_bytes;
            if (entry.vbuf && entry.ibuf) {
                dedup_static_cache_[payload_hash] = DedupStaticEntry{entry.vbuf, entry.ibuf, vertex_count, index_count, use16};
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
            allocated_gpu_bytes_ -= entry.gpu_bytes;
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
            const uint64_t payload_hash = HashMeshPayload(base_verts, vbytes, idx_ptr, ibytes);
            auto dit = dedup_skin_cache_.find(payload_hash);
            if (dit != dedup_skin_cache_.end() &&
                dit->second.vcount == vertex_count && dit->second.icount == index_count &&
                dit->second.use_16bit_indices == use16 &&
                dit->second.base_vbuf && dit->second.ibuf) {
                entry.base_vbuf = dit->second.base_vbuf;
                entry.ibuf = dit->second.ibuf;
                entry.vcount = vertex_count;
                entry.icount = index_count;
                entry.use_16bit_indices = use16;
                entry.gpu_bytes = 0u; // Deduplicated shared GPU allocation (eliminates duplicate 40MB+ skeletal buffers!)
                return true;
            }
            if (vbytes + ibytes >= 65536u) {
                id<MTLBuffer> dv = [device_ newBufferWithLength:vbytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> di = [device_ newBufferWithLength:ibytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> sv = [device_ newBufferWithBytes:base_verts length:vbytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> si = [device_ newBufferWithBytes:idx_ptr length:ibytes options:MTLResourceStorageModeShared];
                if (dv && di && sv && si) {
                    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:sv sourceOffset:0 toBuffer:dv destinationOffset:0 size:vbytes];
                    [blit copyFromBuffer:si sourceOffset:0 toBuffer:di destinationOffset:0 size:ibytes];
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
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
            entry.gpu_bytes = vbytes + ibytes;
            allocated_gpu_bytes_ += entry.gpu_bytes;
            if (entry.base_vbuf && entry.ibuf) {
                dedup_skin_cache_[payload_hash] = DedupSkinEntry{entry.base_vbuf, entry.ibuf, vertex_count, index_count, use16};
            }
            return entry.base_vbuf != nil && entry.ibuf != nil;
        }
    }

    void ReleaseMeshBuffer(const Uuid7& mesh_id) override {
        auto it = mesh_cache_.find(mesh_id);
        if (it != mesh_cache_.end()) {
            allocated_gpu_bytes_ -= it->second.gpu_bytes;
            mesh_cache_.erase(it);
        }
        persistent_scene_slots_.erase(mesh_id);
    }

    bool UploadTextureRGBA8(const Uuid7& texture_id, int width, int height, const uint8_t* rgba8) override {
        if (!initialized_ || !rgba8 || width <= 0 || height <= 0) return false;
        @autoreleasepool {
            BOOL wantMip = (width > 1 || height > 1) ? YES : NO;
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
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
                if (tex && staging) {
                    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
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
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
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
                    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit generateMipmapsForTexture:tex];
                    [blit endEncoding];
                    [cb commit];
                }
            }
            uint64_t base_bytes = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4ULL;
            uint64_t total_bytes = wantMip ? (base_bytes * 4ULL / 3ULL) : base_bytes;
            auto old_it = texture_gpu_bytes_.find(texture_id);
            if (old_it != texture_gpu_bytes_.end()) allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, old_it->second);
            texture_gpu_bytes_[texture_id] = total_bytes;
            allocated_gpu_bytes_ += total_bytes;
            texture_cache_[texture_id] = tex;
            return true;
        }
    }

    bool UploadTextureCompressed(const Uuid7& texture_id, ECompressedTexFormat fmt,
                                 int width, int height, const std::vector<CompressedMipLevel>& mips) override {
        if (!initialized_ || !texture_id.IsValid() || width <= 0 || height <= 0 || mips.empty()) return false;
        MTLPixelFormat mtl_fmt = MTLPixelFormatInvalid;
        int bw = 4, bh = 4;
        size_t bbytes = 16;
        if (!GetCompressedFormatBlockInfo(fmt, bw, bh, bbytes)) return false;
        switch (fmt) {
            case ECompressedTexFormat::BC1_DXT1: mtl_fmt = MTLPixelFormatBC1_RGBA; break;
            case ECompressedTexFormat::BC3_DXT5: mtl_fmt = MTLPixelFormatBC3_RGBA; break;
            case ECompressedTexFormat::BC4_ATI1: mtl_fmt = MTLPixelFormatBC4_RUnorm; break;
            case ECompressedTexFormat::BC5_ATI2: mtl_fmt = MTLPixelFormatBC5_RGUnorm; break;
            case ECompressedTexFormat::BC7:      mtl_fmt = MTLPixelFormatBC7_RGBAUnorm; break;
            case ECompressedTexFormat::ASTC_4x4: mtl_fmt = MTLPixelFormatASTC_4x4_LDR; break;
            case ECompressedTexFormat::ASTC_6x6: mtl_fmt = MTLPixelFormatASTC_6x6_LDR; break;
            case ECompressedTexFormat::ASTC_8x8: mtl_fmt = MTLPixelFormatASTC_8x8_LDR; break;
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

            // Compute packed staging offsets (16-byte aligned) for single blit into MTLStorageModePrivate texture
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
            if (tex && staging && !copies.empty()) {
                uint8_t* dst_base = static_cast<uint8_t*>([staging contents]);
                for (const auto& cp : copies) {
                    const auto& m = mips[cp.level];
                    std::memcpy(dst_base + cp.off, m.data.data(), m.data.size());
                    if (cp.bpi > m.data.size()) {
                        std::memset(dst_base + cp.off + m.data.size(), 0, cp.bpi - m.data.size());
                    }
                }
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (const auto& cp : copies) {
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
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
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
            texture_gpu_bytes_[texture_id] = total_bytes;
            allocated_gpu_bytes_ += total_bytes;
            texture_cache_[texture_id] = tex;
            return true;
        }
    }

    void ReleaseTexture(const Uuid7& texture_id) override {
        auto it = texture_cache_.find(texture_id);
        if (it != texture_cache_.end()) texture_cache_.erase(it);
        auto bit = texture_gpu_bytes_.find(texture_id);
        if (bit != texture_gpu_bytes_.end()) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, bit->second);
            texture_gpu_bytes_.erase(bit);
        }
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
                std::fprintf(stderr, "LogOoovioMetal: Error: Metal command buffer error: %s\n",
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
                std::fprintf(stderr, "LogOoovioMetal: Error: Metal command buffer error: %s\n",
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
        if (!initialized_) return false;
        @autoreleasepool {
            id<CAMetalDrawable> drawable = nil;
            id<MTLTexture> colorTarget = offscreen_color_;
            if (!headless_ && drawable_layer) {
                CAMetalLayer* layer = (__bridge CAMetalLayer*)drawable_layer;
                drawable = [layer nextDrawable];
                if (drawable) colorTarget = drawable.texture;
            }
            if (!colorTarget) return false;

            if (static_cast<int>(colorTarget.width) != width_ || static_cast<int>(colorTarget.height) != height_) {
                Resize(static_cast<int>(colorTarget.width), static_cast<int>(colorTarget.height));
                if (!drawable) colorTarget = offscreen_color_;
            }

            GpuFrameConstants frame = frame_in;
            if (!taa_initialized_) {
                frame.jitter_params[2] = 0.0f; // Never read uninitialized TAA history on frame 0 / resize!
            }
            if (frame_cb_buf_) {
                std::memcpy([frame_cb_buf_ contents], &frame, sizeof(frame));
            }
            const uint32_t aaa_flags = static_cast<uint32_t>(frame.jitter_params[3]);
            const bool enable_gtao = ((aaa_flags & 1u) != 0u);
            const bool enable_bloom = ((aaa_flags & 4u) != 0u) && (frame.post_params[1] > 1e-3f);
            const uint32_t local_shadow_cnt = std::min<uint32_t>(static_cast<uint32_t>(frame.pp_fade_sss[3]), 4u);

            last_pass_timings_.clear();
            auto markPass = [&](const char* name, double t_start) {
                last_pass_timings_.push_back({name, (FPlatformTime::Seconds() - t_start) * 1000.0, 0.0});
            };

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];

            // Pass 0: Batched Zero-Copy GPU-Resident Compute Skinning + Morphs
            double tp = FPlatformTime::Seconds();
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
                    uint32_t has_prev_bones;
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
                    if (!inst.vbuf || inst.vcount != sa.vcount) {
                        allocated_gpu_bytes_ -= inst.gpu_bytes;
                        size_t vbytes = sizeof(GpuVertex) * sa.vcount;
                        size_t pbytes = sizeof(float) * 4u * sa.vcount;
                        inst.vbuf = [device_ newBufferWithLength:vbytes options:MTLResourceStorageModePrivate];
                        inst.prev_pos_buf = [device_ newBufferWithLength:pbytes options:MTLResourceStorageModePrivate];
                        inst.ibuf = sa.ibuf;
                        inst.vcount = sa.vcount;
                        inst.icount = sa.icount;
                        inst.use_16bit_indices = sa.use_16bit_indices;
                        inst.is_skinned_inst = true;
                        inst.gpu_bytes = vbytes + pbytes;
                        allocated_gpu_bytes_ += (vbytes + pbytes);
                    }
                    if (!inst.prev_pos_buf) {
                        size_t pbytes = sizeof(float) * 4u * sa.vcount;
                        inst.prev_pos_buf = [device_ newBufferWithLength:pbytes options:MTLResourceStorageModePrivate];
                        inst.gpu_bytes += pbytes;
                        allocated_gpu_bytes_ += pbytes;
                    }

                    uint32_t boff = static_cast<uint32_t>(bone_scratch_.size());
                    uint32_t bcnt = sd.bone_count;
                    if (bcnt > 0 && sd.bone_matrices) {
                        bone_scratch_.insert(bone_scratch_.end(), sd.bone_matrices, sd.bone_matrices + bcnt);
                    } else {
                        bone_scratch_.push_back(identity);
                    }

                    uint32_t pboff = static_cast<uint32_t>(prev_bone_scratch_.size());
                    const bool has_prev = (bcnt > 0 && sd.prev_bone_matrices != nullptr);
                    if (has_prev) {
                        prev_bone_scratch_.insert(prev_bone_scratch_.end(), sd.prev_bone_matrices, sd.prev_bone_matrices + bcnt);
                    } else if (bcnt > 0 && sd.bone_matrices) {
                        prev_bone_scratch_.insert(prev_bone_scratch_.end(), sd.bone_matrices, sd.bone_matrices + bcnt);
                    } else {
                        prev_bone_scratch_.push_back(identity);
                    }
                    inst.has_prev_pos = has_prev;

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
                    resolved.push_back({sa.base_vbuf, inst.vbuf, inst.prev_pos_buf, sa.vcount,
                                        boff, bcnt, pboff, has_prev ? 1u : 0u, doff, dcnt});
                }

                if (!resolved.empty()) {
                    size_t boneBytes = sizeof(GpuMat4) * std::max<size_t>(1, bone_scratch_.size());
                    if (!bone_ring_buf_ || bone_ring_buf_.length < boneBytes) {
                        bone_ring_buf_ = [device_ newBufferWithLength:std::max<size_t>(boneBytes, 65536u)
                                                              options:MTLResourceStorageModeShared];
                    }
                    std::memcpy([bone_ring_buf_ contents], bone_scratch_.data(), sizeof(GpuMat4) * bone_scratch_.size());

                    size_t prevBoneBytes = sizeof(GpuMat4) * std::max<size_t>(1, prev_bone_scratch_.size());
                    if (!prev_bone_ring_buf_ || prev_bone_ring_buf_.length < prevBoneBytes) {
                        prev_bone_ring_buf_ = [device_ newBufferWithLength:std::max<size_t>(prevBoneBytes, 65536u)
                                                                   options:MTLResourceStorageModeShared];
                    }
                    std::memcpy([prev_bone_ring_buf_ contents], prev_bone_scratch_.data(), sizeof(GpuMat4) * prev_bone_scratch_.size());

                    size_t deltaBytes = sizeof(GpuMorphDelta) * std::max<size_t>(1, delta_scratch_.size());
                    if (!delta_ring_buf_ || delta_ring_buf_.length < deltaBytes) {
                        delta_ring_buf_ = [device_ newBufferWithLength:std::max<size_t>(deltaBytes, 65536u)
                                                               options:MTLResourceStorageModeShared];
                    }
                    std::memcpy([delta_ring_buf_ contents], delta_scratch_.data(), sizeof(GpuMorphDelta) * delta_scratch_.size());

                    id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
                    [cenc setComputePipelineState:skin_pso_];
                    NSUInteger tg = std::min<NSUInteger>(skin_pso_.maxTotalThreadsPerThreadgroup, 256);
                    for (const auto& rd : resolved) {
                        SkinParamsGpu params{rd.vertex_count, rd.bone_count, rd.delta_count, rd.has_prev_bones};
                        [cenc setBuffer:rd.in_vbuf offset:0 atIndex:0];
                        [cenc setBuffer:bone_ring_buf_ offset:sizeof(GpuMat4) * rd.bone_offset atIndex:1];
                        [cenc setBuffer:delta_ring_buf_ offset:sizeof(GpuMorphDelta) * rd.delta_offset atIndex:2];
                        [cenc setBuffer:rd.out_vbuf offset:0 atIndex:3];
                        [cenc setBytes:&params length:sizeof(params) atIndex:4];
                        [cenc setBuffer:prev_bone_ring_buf_ offset:sizeof(GpuMat4) * rd.prev_bone_offset atIndex:5];
                        [cenc setBuffer:rd.out_prev_pos_buf offset:0 atIndex:6];
                        [cenc dispatchThreads:MTLSizeMake(rd.vertex_count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    }
                    [cenc endEncoding];
                }
            }
            markPass("SkinningCompute", tp);

            // Pass 0b: GPU Prefiltered Physical HDR Sky Cubemap IBL + 1-shot GGX BRDF LUT
            tp = FPlatformTime::Seconds();
            if (sky_ibl_cubemap_ && brdf_lut_tex_ && brdf_lut_pso_ && sky_ibl_bake_pso_ && sky_ibl_prefilter_pso_) {
                bool sun_changed = !sky_ibl_valid_;
                const float cur_sun[8] = {
                    frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2], frame.sun_dir[3],
                    frame.sun_color[0], frame.sun_color[1], frame.sun_color[2], frame.sky_color[0]
                };
                if (!sun_changed) {
                    for (int k = 0; k < 8; ++k) {
                        if (std::fabs(cur_sun[k] - last_ibl_sun_[k]) > 1e-3f) { sun_changed = true; break; }
                    }
                }
                const bool refresh_sky = sun_changed || ((++sky_ibl_frame_ % 32u) == 0u);
                if (!brdf_lut_baked_ || refresh_sky) {
                    id<MTLComputeCommandEncoder> ienc = [cb computeCommandEncoder];
                    if (!brdf_lut_baked_) {
                        [ienc setComputePipelineState:brdf_lut_pso_];
                        [ienc setTexture:brdf_lut_tex_ atIndex:0];
                        [ienc dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        brdf_lut_baked_ = true;
                    }
                    if (refresh_sky && sky_ibl_cubemap_) {
                        id<MTLTexture> mip0_view = [sky_ibl_cubemap_ newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                       textureType:MTLTextureType2DArray
                                                                                            levels:NSMakeRange(0, 1)
                                                                                            slices:NSMakeRange(0, 6)];
                        if (mip0_view) {
                            [ienc setComputePipelineState:sky_ibl_bake_pso_];
                            [ienc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                            [ienc setTexture:mip0_view atIndex:0];
                            [ienc dispatchThreads:MTLSizeMake(64, 64, 6) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        }
                        [ienc memoryBarrierWithScope:MTLBarrierScopeTextures];
                        id<MTLTexture> mip0_cube_view = [sky_ibl_cubemap_ newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                            textureType:MTLTextureTypeCube
                                                                                                 levels:NSMakeRange(0, 1)
                                                                                                 slices:NSMakeRange(0, 6)];
                        [ienc setComputePipelineState:sky_ibl_prefilter_pso_];
                        [ienc setTexture:(mip0_cube_view ? mip0_cube_view : sky_ibl_cubemap_) atIndex:0];
                        for (NSUInteger mip = 1; mip < 5; ++mip) {
                            NSUInteger msz = 64u >> mip;
                            id<MTLTexture> mv = [sky_ibl_cubemap_ newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                    textureType:MTLTextureType2DArray
                                                                                         levels:NSMakeRange(mip, 1)
                                                                                         slices:NSMakeRange(0, 6)];
                            if (!mv) continue;
                            float pp[4] = {static_cast<float>(mip) / 4.0f, 0.0f, 0.0f, 0.0f};
                            [ienc setTexture:mv atIndex:1];
                            [ienc setBytes:pp length:sizeof(pp) atIndex:0];
                            NSUInteger tg = std::min<NSUInteger>(msz, 8u);
                            [ienc dispatchThreads:MTLSizeMake(msz, msz, 6) threadsPerThreadgroup:MTLSizeMake(tg, tg, 1)];
                        }
                        std::memcpy(last_ibl_sun_, cur_sun, sizeof(cur_sun));
                        sky_ibl_valid_ = true;
                    }
                    [ienc endEncoding];
                }
            }
            markPass("SkyIBL_Prefilter", tp);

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
                        out_u.material_params[3] = 1.f;
                    }
                }
                return tex;
            };

            // Pass 1: 3-Cascade 2048x2048 Directional Sun Shadow Map Depth Passes
            tp = FPlatformTime::Seconds();
            if (frame.shadow_params[0] > 0.5f && shadow_depth_tex_ && shadow_pso_) {
                for (uint32_t cidx = 0; cidx < 3u; ++cidx) {
                    MTLRenderPassDescriptor* spd = [MTLRenderPassDescriptor renderPassDescriptor];
                    spd.depthAttachment.texture = shadow_depth_tex_;
                    spd.depthAttachment.slice = cidx;
                    spd.depthAttachment.loadAction = MTLLoadActionClear;
                    spd.depthAttachment.storeAction = MTLStoreActionStore;
                    spd.depthAttachment.clearDepth = 1.0;

                    id<MTLRenderCommandEncoder> senc = [cb renderCommandEncoderWithDescriptor:spd];
                    id<MTLRenderPipelineState> curSPSO = shadow_pso_;
                    [senc setRenderPipelineState:curSPSO];
                    [senc setDepthStencilState:depth_opaque_];
                    [senc setVertexBuffer:frame_cb_buf_ offset:0 atIndex:1];
                    [senc setVertexBytes:&cidx length:sizeof(cidx) atIndex:3];
                    [senc setFragmentSamplerState:linear_sampler_ atIndex:0];
                    const float max_dist_sq = (cidx == 0u) ? (4500.f * 4500.f) : ((cidx == 1u) ? (18000.f * 18000.f) : (60000.f * 60000.f));
                    for (const auto& item : draws) {
                        if (item.translucent || !item.cast_shadow || !item.in_shadow_range) continue;
                        if (cidx < 2u && item.camera_dist_sq > max_dist_sq) continue;
                        if (cidx == 1u && item.bound_radius > 0.f && item.bound_radius < 35.f && item.camera_dist_sq > (4000.f * 4000.f)) continue;
                        if (cidx == 2u && item.bound_radius > 0.f && item.bound_radius < 120.f) continue;
                        CachedMeshBuffers* mb = ResolveMesh(item);
                        if (!mb || !mb->vbuf || !mb->ibuf) continue;
                        id<MTLRenderPipelineState> wantSPSO = (item.masked && shadow_masked_pso_) ? shadow_masked_pso_ : shadow_pso_;
                        if (wantSPSO != curSPSO) {
                            [senc setRenderPipelineState:wantSPSO];
                            curSPSO = wantSPSO;
                        }
                        uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= mb->icount)
                            ? item.index_count : mb->icount;
                        uint32_t fidx = (item.first_index + icount <= mb->icount) ? item.first_index : 0u;
                        [senc setVertexBuffer:mb->vbuf offset:0 atIndex:0];
                        if (item.masked && shadow_masked_pso_) {
                            GpuDrawUniforms mu;
                            id<MTLTexture> mtex = resolveMaskedShadow(item, mu);
                            [senc setVertexBytes:&mu length:sizeof(mu) atIndex:2];
                            [senc setFragmentBytes:&mu length:sizeof(mu) atIndex:1];
                            [senc setFragmentTexture:mtex atIndex:0];
                        } else {
                            [senc setVertexBytes:&item.uniforms length:sizeof(item.uniforms) atIndex:2];
                        }
                        [senc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                         indexCount:icount
                                          indexType:(mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                        indexBuffer:mb->ibuf
                                  indexBufferOffset:static_cast<NSUInteger>(fidx) * (mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                    }
                    [senc endEncoding];
                }
            }
            markPass("ShadowCSM_3Cascade", tp);

            // Pass 1b: 4-Slot 512x512 Local Spot Light Shadow Depth Passes (zero-cost skip when 0 shadowed spot lights)
            tp = FPlatformTime::Seconds();
            if (local_shadow_cnt > 0u && local_shadow_depth_tex_ && local_shadow_pso_) {
                for (uint32_t sidx = 0; sidx < local_shadow_cnt; ++sidx) {
                    MTLRenderPassDescriptor* lpd = [MTLRenderPassDescriptor renderPassDescriptor];
                    lpd.depthAttachment.texture = local_shadow_depth_tex_;
                    lpd.depthAttachment.slice = sidx;
                    lpd.depthAttachment.loadAction = MTLLoadActionClear;
                    lpd.depthAttachment.storeAction = MTLStoreActionStore;
                    lpd.depthAttachment.clearDepth = 1.0;

                    id<MTLRenderCommandEncoder> lenc = [cb renderCommandEncoderWithDescriptor:lpd];
                    id<MTLRenderPipelineState> curLPSO = local_shadow_pso_;
                    [lenc setRenderPipelineState:curLPSO];
                    [lenc setDepthStencilState:depth_opaque_];
                    [lenc setVertexBuffer:frame_cb_buf_ offset:0 atIndex:1];
                    [lenc setVertexBytes:&sidx length:sizeof(sidx) atIndex:3];
                    [lenc setFragmentSamplerState:linear_sampler_ atIndex:0];
                    for (const auto& item : draws) {
                        if (item.translucent || !item.cast_shadow) continue;
                        CachedMeshBuffers* mb = ResolveMesh(item);
                        if (!mb || !mb->vbuf || !mb->ibuf) continue;
                        id<MTLRenderPipelineState> wantLPSO = (item.masked && local_shadow_masked_pso_) ? local_shadow_masked_pso_ : local_shadow_pso_;
                        if (wantLPSO != curLPSO) {
                            [lenc setRenderPipelineState:wantLPSO];
                            curLPSO = wantLPSO;
                        }
                        uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= mb->icount)
                            ? item.index_count : mb->icount;
                        uint32_t fidx = (item.first_index + icount <= mb->icount) ? item.first_index : 0u;
                        [lenc setVertexBuffer:mb->vbuf offset:0 atIndex:0];
                        if (item.masked && local_shadow_masked_pso_) {
                            GpuDrawUniforms mu;
                            id<MTLTexture> mtex = resolveMaskedShadow(item, mu);
                            [lenc setVertexBytes:&mu length:sizeof(mu) atIndex:2];
                            [lenc setFragmentBytes:&mu length:sizeof(mu) atIndex:1];
                            [lenc setFragmentTexture:mtex atIndex:0];
                        } else {
                            [lenc setVertexBytes:&item.uniforms length:sizeof(item.uniforms) atIndex:2];
                        }
                        [lenc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                         indexCount:icount
                                          indexType:(mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                        indexBuffer:mb->ibuf
                                  indexBufferOffset:static_cast<NSUInteger>(fidx) * (mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                    }
                    [lenc endEncoding];
                }
            }
            markPass("ShadowLocalSpots", tp);

            // Pass 1b2: Omnidirectional Point-Light Shadow Cubemaps (up to 4 lights x 6 faces, zero-cost skip when 0)
            tp = FPlatformTime::Seconds();
            const uint32_t point_shadow_cnt = std::min<uint32_t>(
                static_cast<uint32_t>(std::max(0.f, point_shadow_info_.near_far_cnt[2])), 4u);
            if (point_shadow_cnt > 0u && point_shadow_cube_tex_ && point_shadow_pso_) {
                for (uint32_t slot = 0; slot < point_shadow_cnt; ++slot) {
                    for (uint32_t face = 0; face < 6u; ++face) {
                        MTLRenderPassDescriptor* ppd = [MTLRenderPassDescriptor renderPassDescriptor];
                        ppd.depthAttachment.texture = point_shadow_cube_tex_;
                        ppd.depthAttachment.slice = slot * 6u + face;
                        ppd.depthAttachment.loadAction = MTLLoadActionClear;
                        ppd.depthAttachment.storeAction = MTLStoreActionStore;
                        ppd.depthAttachment.clearDepth = 1.0;

                        id<MTLRenderCommandEncoder> penc = [cb renderCommandEncoderWithDescriptor:ppd];
                        id<MTLRenderPipelineState> curPPSO = point_shadow_pso_;
                        [penc setRenderPipelineState:curPPSO];
                        [penc setDepthStencilState:depth_opaque_];
                        [penc setVertexBytes:&point_shadow_mats_.face_vp[slot][face] length:sizeof(GpuMat4) atIndex:1];
                        [penc setFragmentSamplerState:linear_sampler_ atIndex:0];
                        for (const auto& item : draws) {
                            if (item.translucent || !item.cast_shadow) continue;
                            CachedMeshBuffers* mb = ResolveMesh(item);
                            if (!mb || !mb->vbuf || !mb->ibuf) continue;
                            id<MTLRenderPipelineState> wantPPSO = (item.masked && point_shadow_masked_pso_)
                                ? point_shadow_masked_pso_ : point_shadow_pso_;
                            if (wantPPSO != curPPSO) {
                                [penc setRenderPipelineState:wantPPSO];
                                curPPSO = wantPPSO;
                            }
                            uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= mb->icount)
                                ? item.index_count : mb->icount;
                            uint32_t fidx = (item.first_index + icount <= mb->icount) ? item.first_index : 0u;
                            [penc setVertexBuffer:mb->vbuf offset:0 atIndex:0];
                            if (item.masked && point_shadow_masked_pso_) {
                                GpuDrawUniforms mu;
                                id<MTLTexture> mtex = resolveMaskedShadow(item, mu);
                                [penc setVertexBytes:&mu length:sizeof(mu) atIndex:2];
                                [penc setFragmentBytes:&mu length:sizeof(mu) atIndex:1];
                                [penc setFragmentTexture:mtex atIndex:0];
                            } else {
                                [penc setVertexBytes:&item.uniforms length:sizeof(item.uniforms) atIndex:2];
                            }
                            [penc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                             indexCount:icount
                                              indexType:(mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                            indexBuffer:mb->ibuf
                                      indexBufferOffset:static_cast<NSUInteger>(fidx) * (mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                        }
                        [penc endEncoding];
                    }
                }
            }
            markPass("ShadowPointCubes", tp);

            // Pass 1d: Virtual Shadow Maps (VSM) Physical Atlas Rasterization (lazy allocation — 0 MB when r.Shadow.Virtual == 0)
            tp = FPlatformTime::Seconds();
            const bool enable_vsm = ((aaa_flags & 2048u) != 0u) && (frame.shadow_params[0] > 0.5f) &&
                                    (vsm_mark_pso_ != nil) && (vsm_page_pso_ != nil);
            VsmGpuUniformsGpu vsm_u{};
            vsm_u.params[0] = 0u;
            vsm_u.params[1] = FVioVirtualShadowMap::kPagesPerAxis;
            vsm_u.params[2] = FVioVirtualShadowMap::kPhysicalPagesPerAxis;
            vsm_u.params[3] = 0u;
            last_gpu_driven_stats_ = GpuIndirectStats{};
            if (enable_vsm) {
                const uint32_t total_vsm_pages = FVioVirtualShadowMap::kClipmapLevels * FVioVirtualShadowMap::kPagesPerClipmap;
                if (!vsm_atlas_tex_) {
                    MTLTextureDescriptor* vtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                                   width:FVioVirtualShadowMap::kPhysicalAtlasRes
                                                                                                  height:FVioVirtualShadowMap::kPhysicalAtlasRes
                                                                                               mipmapped:NO];
                    vtd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                    vtd.storageMode = MTLStorageModePrivate;
                    vsm_atlas_tex_ = [device_ newTextureWithDescriptor:vtd];
                    const size_t pt_bytes = static_cast<size_t>(total_vsm_pages) * sizeof(uint32_t);
                    vsm_page_req_buf_ = [device_ newBufferWithLength:pt_bytes options:MTLResourceStorageModeShared];
                    vsm_page_table_buf_ = [device_ newBufferWithLength:pt_bytes options:MTLResourceStorageModeShared];
                    if (vsm_page_req_buf_) std::memset([vsm_page_req_buf_ contents], 0, pt_bytes);
                    if (vsm_page_table_buf_) std::memset([vsm_page_table_buf_ contents], 0, pt_bytes);
                    vsm_gpu_bytes_ = static_cast<uint64_t>(FVioVirtualShadowMap::kPhysicalAtlasRes) *
                                     static_cast<uint64_t>(FVioVirtualShadowMap::kPhysicalAtlasRes) * 4ULL +
                                     static_cast<uint64_t>(pt_bytes) * 2ULL;
                    allocated_gpu_bytes_ += vsm_gpu_bytes_;
                    vsm_atlas_initialized_ = false;
                }
                if (vsm_atlas_tex_ && vsm_page_req_buf_ && vsm_page_table_buf_) {
                    vsm_.UpdateClipmaps(FVector(frame.camera_pos[0], frame.camera_pos[1], frame.camera_pos[2]),
                                        FVector(frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2]));
                    vsm_req_scratch_.assign(total_vsm_pages, 0u);
                    if (!vsm_atlas_initialized_) {
                        // Frame 0 seed: request central 8x8 virtual pages around camera in each clipmap level
                        for (uint32_t lvl = 0u; lvl < FVioVirtualShadowMap::kClipmapLevels; ++lvl) {
                            for (uint32_t dy = 60u; dy < 68u; ++dy) {
                                for (uint32_t dx = 60u; dx < 68u; ++dx) {
                                    vsm_req_scratch_[FVioVirtualShadowMap::FlatPageIndex(lvl, dx, dy)] = 1u;
                                }
                            }
                        }
                    } else {
                        std::memcpy(vsm_req_scratch_.data(), [vsm_page_req_buf_ contents],
                                    static_cast<size_t>(total_vsm_pages) * sizeof(uint32_t));
                    }
                    vsm_.ProcessPageRequests(vsm_req_scratch_, ++vsm_frame_counter_, vsm_dirty_pages_);

                    if (!vsm_atlas_initialized_ || !vsm_dirty_pages_.empty()) {
                        MTLRenderPassDescriptor* vpd = [MTLRenderPassDescriptor renderPassDescriptor];
                        vpd.depthAttachment.texture = vsm_atlas_tex_;
                        vpd.depthAttachment.loadAction = vsm_atlas_initialized_ ? MTLLoadActionLoad : MTLLoadActionClear;
                        vpd.depthAttachment.storeAction = MTLStoreActionStore;
                        vpd.depthAttachment.clearDepth = 1.0;

                        id<MTLRenderCommandEncoder> venc = [cb renderCommandEncoderWithDescriptor:vpd];
                        uint32_t page_cap = vsm_atlas_initialized_ ? 32u : 64u;
                        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Virtual.MaxPagesPerFrame"))) {
                            page_cap = static_cast<uint32_t>(std::clamp(cv->GetInt(), 1, 64));
                        }
                        const uint32_t max_pages = std::min<uint32_t>(static_cast<uint32_t>(vsm_dirty_pages_.size()), page_cap);
                        vsm_page_draws_scratch_.reserve(draws.size());
                        for (uint32_t pi = 0u; pi < max_pages; ++pi) {
                            const auto& dp = vsm_dirty_pages_[pi];
                            float page_planes[6][4];
                            ExtractFrustumPlanesFromVP(dp.page_view_proj, page_planes);
                            const float min_coarse_r = (dp.clipmap_level >= 2u)
                                ? (40.0f * static_cast<float>(1u << (dp.clipmap_level - 1u))) : 0.0f;

                            vsm_page_draws_scratch_.clear();
                            for (size_t di = 0; di < draws.size(); ++di) {
                                const auto& item = draws[di];
                                if (item.translucent || !item.cast_shadow || !item.in_shadow_range) continue;
                                if (item.bound_radius > 0.0f) {
                                    if (min_coarse_r > 0.0f && item.bound_radius < min_coarse_r) {
                                        last_gpu_driven_stats_.vsm_draws_culled++;
                                        continue;
                                    }
                                    if (!IsSphereInsideFrustumPlanes(page_planes, item.bound_origin, item.bound_radius)) {
                                        last_gpu_driven_stats_.vsm_draws_culled++;
                                        continue;
                                    }
                                }
                                vsm_page_draws_scratch_.push_back(static_cast<uint32_t>(di));
                            }

                            // Skip empty tiles completely on initial full-atlas clear
                            if (vsm_page_draws_scratch_.empty() && !vsm_atlas_initialized_) continue;

                            const NSUInteger px = static_cast<NSUInteger>(dp.physical_page_x) * FVioVirtualShadowMap::kPageSize;
                            const NSUInteger py = static_cast<NSUInteger>(dp.physical_page_y) * FVioVirtualShadowMap::kPageSize;
                            const NSUInteger ps = FVioVirtualShadowMap::kPageSize;
                            MTLViewport vp{static_cast<double>(px), static_cast<double>(py),
                                           static_cast<double>(ps), static_cast<double>(ps), 0.0, 1.0};
                            MTLScissorRect sr{px, py, ps, ps};
                            [venc setViewport:vp];
                            [venc setScissorRect:sr];

                            // Clear just this physical tile's depth to 1.0 when loading existing atlas
                            if (vsm_atlas_initialized_ && vsm_clear_tile_pso_ && depth_always_write_) {
                                [venc setRenderPipelineState:vsm_clear_tile_pso_];
                                [venc setDepthStencilState:depth_always_write_];
                                [venc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                            }

                            if (vsm_page_draws_scratch_.empty()) continue;

                            id<MTLRenderPipelineState> curVPSO = vsm_page_pso_;
                            [venc setRenderPipelineState:curVPSO];
                            [venc setDepthStencilState:depth_opaque_];
                            [venc setVertexBytes:&dp.page_view_proj length:sizeof(dp.page_view_proj) atIndex:1];
                            [venc setFragmentSamplerState:linear_sampler_ atIndex:0];
                            for (uint32_t di : vsm_page_draws_scratch_) {
                                const auto& item = draws[di];
                                CachedMeshBuffers* mb = ResolveMesh(item);
                                if (!mb || !mb->vbuf || !mb->ibuf) continue;
                                id<MTLRenderPipelineState> wantVPSO = (item.masked && point_shadow_masked_pso_)
                                    ? point_shadow_masked_pso_ : vsm_page_pso_;
                                if (wantVPSO != curVPSO) {
                                    [venc setRenderPipelineState:wantVPSO];
                                    curVPSO = wantVPSO;
                                }
                                uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= mb->icount)
                                    ? item.index_count : mb->icount;
                                uint32_t fidx = (item.first_index + icount <= mb->icount) ? item.first_index : 0u;
                                [venc setVertexBuffer:mb->vbuf offset:0 atIndex:0];
                                if (item.masked && point_shadow_masked_pso_) {
                                    GpuDrawUniforms mu;
                                    id<MTLTexture> mtex = resolveMaskedShadow(item, mu);
                                    [venc setVertexBytes:&mu length:sizeof(mu) atIndex:2];
                                    [venc setFragmentBytes:&mu length:sizeof(mu) atIndex:1];
                                    [venc setFragmentTexture:mtex atIndex:0];
                                } else {
                                    [venc setVertexBytes:&item.uniforms length:sizeof(item.uniforms) atIndex:2];
                                }
                                [venc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                                 indexCount:icount
                                                  indexType:(mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                                indexBuffer:mb->ibuf
                                          indexBufferOffset:static_cast<NSUInteger>(fidx) * (mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                                last_gpu_driven_stats_.vsm_draws_submitted++;
                            }
                        }
                        [venc endEncoding];
                        vsm_atlas_initialized_ = true;
                    }

                    const std::vector<uint32_t> pt_data = vsm_.GetPageTableData();
                    std::memcpy([vsm_page_table_buf_ contents], pt_data.data(), pt_data.size() * sizeof(uint32_t));
                    for (uint32_t lvl = 0u; lvl < FVioVirtualShadowMap::kClipmapLevels; ++lvl) {
                        const auto& cm = vsm_.GetClipmap(lvl);
                        vsm_u.clipmap_vp[lvl] = cm.view_proj;
                        vsm_u.clipmap_extents[lvl] = cm.half_extent_cm;
                    }
                    vsm_u.params[0] = 1u;
                }
            }
            markPass("VirtualShadowMaps", tp);

            // Pre-pack hardware-instanced model matrices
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
                if (!instance_ring_buf_ || instance_ring_buf_.length < ibytes) {
                    instance_ring_buf_ = [device_ newBufferWithLength:std::max<size_t>(ibytes, 16384u)
                                                              options:MTLResourceStorageModeShared];
                }
                std::memcpy([instance_ring_buf_ contents], instance_scratch_.data(), ibytes);
            }

            // Pass 1c: 3D Clustered Forward+ Dynamic Light Culling (16x9x24 clusters, up to 1024 lights)
            tp = FPlatformTime::Seconds();
            if (clustered_light_count_ > 0u && clustered_light_cull_pso_ &&
                clustered_lights_buf_ && cluster_grid_buf_ && cluster_indices_buf_) {
                uint32_t linfo[4] = {clustered_light_count_, static_cast<uint32_t>(render_w_), static_cast<uint32_t>(render_h_), 0u};
                id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
                [cenc setComputePipelineState:clustered_light_cull_pso_];
                [cenc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                [cenc setBuffer:clustered_lights_buf_ offset:0 atIndex:1];
                [cenc setBytes:linfo length:sizeof(linfo) atIndex:2];
                [cenc setBuffer:cluster_grid_buf_ offset:0 atIndex:3];
                [cenc setBuffer:cluster_indices_buf_ offset:0 atIndex:4];
                [cenc dispatchThreads:MTLSizeMake(16, 9, 24) threadsPerThreadgroup:MTLSizeMake(4, 3, 4)];
                [cenc endEncoding];
            }
            markPass("ClusteredLightCull", tp);

            // Pass 2: Compact 2-Target Hybrid HDR MRT Geometry Pass
            //   2A: Sky + Opaque Pass (clears hdr_color_tex_, normal_rough_tex_, depth_tex_)
            //   2B: If any translucent items exist -> blit scene color/depth copy, then Translucent Pass with screen-space refraction!
            struct IndirectPsoBucket {
                id<MTLRenderPipelineState> pso = nil;
                uint32_t start = 0u;
                uint32_t count = 0u;
            };
            std::vector<IndirectPsoBucket> indirect_buckets;
            uint32_t indirect_draw_count = 0u;
            std::vector<id<MTLResource>> indirect_vs_resources;
            std::vector<id<MTLResource>> indirect_fs_resources;
            id<MTLBuffer> active_vsm_pt_buf = (vsm_u.params[0] != 0u && vsm_page_table_buf_) ? vsm_page_table_buf_ : dummy_vsm_page_table_buf_;
            IndirectCullUniformsExGpu phase2_cull_u{};

            tp = FPlatformTime::Seconds();
            {
                float frame_frustum[6][4];
                ExtractFrustumPlanesFromVP(frame.view_proj, frame_frustum);
                const float vp_y_row_len = std::sqrt(frame.view_proj.m[1] * frame.view_proj.m[1] +
                                                     frame.view_proj.m[5] * frame.view_proj.m[5] +
                                                     frame.view_proj.m[9] * frame.view_proj.m[9]);
                const float proj_y_scale = std::max(0.1f, vp_y_row_len) * static_cast<float>(render_h_) * 0.5f;
                uint32_t cluster_info_u[4] = {clustered_light_count_, static_cast<uint32_t>(render_w_), static_cast<uint32_t>(render_h_), 0u};
                id<MTLTexture> active_vsm_atlas = (vsm_u.params[0] != 0u && vsm_atlas_tex_) ? vsm_atlas_tex_ : dummy_vsm_atlas_tex_;

                bool has_translucent = false;
                for (const auto& item : draws) {
                    if (item.translucent) { has_translucent = true; break; }
                }

                // Pass 1d: GPU-Driven Indirect Draw Culling & PSO-Bucketed MTLIndirectCommandBuffer Encoding (r.GpuDriven.IndirectDraw)
                static std::once_flag reg_gpu_indirect_cv;
                std::call_once(reg_gpu_indirect_cv, []() {
                    IConsoleManager::Get().RegisterConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"), 1);
                });
                bool enable_gpu_indirect = true;
                if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) {
                    enable_gpu_indirect = (cv->GetInt() != 0);
                }
                std::vector<uint8_t> handled_by_indirect(draws.size(), 0u);
                std::vector<uint8_t> handled_by_visbuf(draws.size(), 0u);
                struct VisBufHwTaskCpu {
                    const CachedMeshletMesh* mesh = nullptr;
                    GpuMat4 model{};
                    uint32_t draw_idx = 0u;
                    uint32_t local_meshlet_idx = 0u;
                    uint32_t first_tri = 0u;
                    uint32_t tri_count = 0u;
                };
                std::vector<GpuVisBufDrawDescCpu> visbuf_draws_cpu;
                std::vector<GpuVisBufSwTaskCpu> visbuf_sw_tasks_cpu;
                std::vector<VisBufHwTaskCpu> visbuf_hw_tasks_cpu;
                struct VisBufUniqueMesh {
                    const CachedMeshletMesh* mesh = nullptr;
                    uint32_t vert_off = 0u;
                    uint32_t meshlet_off = 0u;
                    uint32_t mvert_off = 0u;
                    uint32_t mtri_off = 0u;
                };
                std::vector<VisBufUniqueMesh> visbuf_unique_meshes;
                std::unordered_map<Uuid7, size_t> visbuf_mesh_map;
                std::vector<id<MTLTexture>> visbuf_tex_table;
                std::unordered_map<const void*, uint32_t> visbuf_tex_slot_map;
                auto registerVisBufTex = [&](id<MTLTexture> t) -> uint32_t {
                    if (!t) return 0u;
                    const void* key = (__bridge const void*)t;
                    auto it = visbuf_tex_slot_map.find(key);
                    if (it != visbuf_tex_slot_map.end()) return it->second;
                    if (visbuf_tex_table.size() >= 32u) return 0u;
                    uint32_t slot = static_cast<uint32_t>(visbuf_tex_table.size());
                    visbuf_tex_slot_map[key] = slot;
                    visbuf_tex_table.push_back(t);
                    return slot;
                };
                registerVisBufTex(white_tex_);
                uint32_t vb_tot_verts = 0u, vb_tot_meshlets = 0u, vb_tot_mverts = 0u, vb_tot_mtris = 0u;
                const bool visbuf_ready = visbuf_enabled_ && visbuf_clear_pso_ && visbuf_sw_raster_pso_ &&
                                          visbuf_shade_pso_ && visbuf_hw_pso_ && visbuf_hw_id_tex_ &&
                                          visbuf_resolved_depth_tex_ && visbuf_sw_depth_buf_ &&
                                          visbuf_sw_vis_buf_ && visbuf_stats_buf_;
                last_visbuf_stats_ = GpuVisBufStats{};
                if (visbuf_ready) {
                    const float cam_x = frame.camera_pos[0];
                    const float cam_y = frame.camera_pos[1];
                    const float cam_z = frame.camera_pos[2];
                    for (size_t di = 0; di < draws.size(); ++di) {
                        const auto& item = draws[di];
                        if (item.shadow_only || item.translucent || (item.instance_models != nullptr && item.instance_count > 1)) continue;
                        auto mit = meshlet_cache_.find(item.mesh_id);
                        if (mit == meshlet_cache_.end() || mit->second.cpu_meshlets.empty() || !mit->second.hw_ibuf) continue;
                        const CachedMeshletMesh& cm = mit->second;
                        size_t um_idx = 0;
                        auto umit = visbuf_mesh_map.find(item.mesh_id);
                        if (umit == visbuf_mesh_map.end()) {
                            um_idx = visbuf_unique_meshes.size();
                            visbuf_mesh_map[item.mesh_id] = um_idx;
                            visbuf_unique_meshes.push_back({&cm, vb_tot_verts, vb_tot_meshlets, vb_tot_mverts, vb_tot_mtris});
                            vb_tot_verts += cm.vert_count;
                            vb_tot_meshlets += cm.meshlet_count;
                            vb_tot_mverts += cm.meshlet_vert_count;
                            vb_tot_mtris += cm.meshlet_tri_count;
                        } else {
                            um_idx = umit->second;
                        }
                        const auto& um = visbuf_unique_meshes[um_idx];
                        const uint32_t vb_draw_idx = static_cast<uint32_t>(visbuf_draws_cpu.size());
                        GpuVisBufDrawDescCpu dd{};
                        dd.model = item.uniforms.model;
                        dd.base_color[0] = item.uniforms.base_color[0];
                        dd.base_color[1] = item.uniforms.base_color[1];
                        dd.base_color[2] = item.uniforms.base_color[2];
                        dd.base_color[3] = item.uniforms.base_color[3];
                        dd.mat_params[0] = item.uniforms.material_params[0];
                        dd.mat_params[1] = item.uniforms.material_params[1];
                        dd.mat_params[2] = item.uniforms.material_params[2];
                        dd.mat_params[3] = static_cast<float>(item.actor_pick_id);
                        dd.mesh_offsets[0] = um.vert_off;
                        dd.mesh_offsets[1] = um.meshlet_off;
                        dd.mesh_offsets[2] = um.mvert_off;
                        dd.mesh_offsets[3] = um.mtri_off;
                        uint32_t alb_slot = 0u;
                        if (item.texture_id.IsValid()) {
                            auto tit = texture_cache_.find(item.texture_id);
                            if (tit != texture_cache_.end() && tit->second) alb_slot = registerVisBufTex(tit->second);
                        }
                        uint32_t mra_slot = 0u;
                        if (item.roughness_texture_id.IsValid()) {
                            auto rtit = texture_cache_.find(item.roughness_texture_id);
                            if (rtit != texture_cache_.end() && rtit->second) mra_slot = registerVisBufTex(rtit->second);
                        }
                        uint32_t mat_class = 0u;
                        if (dd.mat_params[2] > 0.05f) mat_class = 2u;
                        else if (dd.mat_params[0] > 0.5f) mat_class = 3u;
                        else if (alb_slot > 0u) mat_class = 1u;
                        dd.tex_indices[0] = alb_slot;
                        dd.tex_indices[1] = 0u;
                        dd.tex_indices[2] = mra_slot;
                        dd.tex_indices[3] = mat_class;
                        visbuf_draws_cpu.push_back(dd);

                        const float sx = std::sqrt(dd.model.m[0]*dd.model.m[0] + dd.model.m[1]*dd.model.m[1] + dd.model.m[2]*dd.model.m[2]);
                        const float sy = std::sqrt(dd.model.m[4]*dd.model.m[4] + dd.model.m[5]*dd.model.m[5] + dd.model.m[6]*dd.model.m[6]);
                        const float sz = std::sqrt(dd.model.m[8]*dd.model.m[8] + dd.model.m[9]*dd.model.m[9] + dd.model.m[10]*dd.model.m[10]);
                        const float max_s = std::max(0.001f, std::max(sx, std::max(sy, sz)));

                        for (uint32_t lm = 0u; lm < cm.meshlet_count; ++lm) {
                            const FVioMeshlet& m = cm.cpu_meshlets[lm];
                            if (m.lod_level != 0u || m.triangle_count == 0u) continue;
                            const float wx = dd.model.m[0]*m.bound_center[0] + dd.model.m[4]*m.bound_center[1] + dd.model.m[8]*m.bound_center[2] + dd.model.m[12];
                            const float wy = dd.model.m[1]*m.bound_center[0] + dd.model.m[5]*m.bound_center[1] + dd.model.m[9]*m.bound_center[2] + dd.model.m[13];
                            const float wz = dd.model.m[2]*m.bound_center[0] + dd.model.m[6]*m.bound_center[1] + dd.model.m[10]*m.bound_center[2] + dd.model.m[14];
                            const float wr = std::max(m.bound_radius * max_s, 1.0f);
                            const float dx = wx - cam_x, dy = wy - cam_y, dz = wz - cam_z;
                            const float dist = std::max(std::sqrt(dx*dx + dy*dy + dz*dz), 1.0f);
                            const float screen_diam_px = (wr * 2.0f * proj_y_scale) / dist;
                            const float avg_tri_px = screen_diam_px / std::max(1.0f, std::sqrt(static_cast<float>(m.triangle_count)));
                            if (avg_tri_px < 10.0f || screen_diam_px < 48.0f) {
                                visbuf_sw_tasks_cpu.push_back({vb_draw_idx, lm, um.meshlet_off + lm, 0u});
                            } else {
                                visbuf_hw_tasks_cpu.push_back({&cm, dd.model, vb_draw_idx, lm, m.triangle_offset, m.triangle_count});
                            }
                        }
                        handled_by_visbuf[di] = 1u;
                    }
                }
                id<MTLTexture> active_rvt_pt = (rvt_u_.dims_enabled[3] != 0u && rvt_page_table_tex_) ? rvt_page_table_tex_ : dummy_rvt_pt_tex_;
                id<MTLTexture> active_rvt_atlas = (rvt_u_.dims_enabled[3] != 0u && rvt_physical_atlas_tex_) ? rvt_physical_atlas_tex_ : white_tex_;
                if (@available(macOS 13.0, *)) {
                    if (enable_gpu_indirect && (!indirect_cmd_buf_ || !indirect_encode_pbr_pso_ || !pbr_indirect_opaque_pso_)) {
                        static bool logged_ind_missing = false;
                        if (!logged_ind_missing) {
                            logged_ind_missing = true;
                            Telemetry::Get().EmitLog("LogOoovioMetal", LogSeverity::Warning,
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
                        };
                        std::vector<PendingIndirectEntry> pending_entries;
                        pending_entries.reserve(draws.size());
                        for (size_t di = 0; di < draws.size() && pending_entries.size() < 16384u; ++di) {
                            const auto& item = draws[di];
                            if (item.shadow_only || item.translucent) continue;
                            if (handled_by_visbuf[di]) continue;
                            if (item.instance_models != nullptr && item.instance_count > 1) continue;
                            if (item.use_meshlet_shader && meshlet_pbr_pso_ && meshlet_cache_.find(item.mesh_id) != meshlet_cache_.end()) continue;
                            id<MTLRenderPipelineState> target_pso = pbr_indirect_opaque_pso_;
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
                            pending_entries.push_back({target_pso, di, is_custom});
                        }

                        // Group draws into contiguous PSO buckets for single-pass MTLIndirectCommandBuffer replay
                        std::stable_sort(pending_entries.begin(), pending_entries.end(),
                                         [](const PendingIndirectEntry& a, const PendingIndirectEntry& b) {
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
                                    u.material_params[3] = 1.f;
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
                                    u.material_params[3] = 1.f;
                                }
                            }
                            if (item.masked) u.extra_params[0] = std::max(item.opacity_mask_clip, 0.01f);

                            // Persistent GPU Scene slot table keyed by UUIDv7 mesh_id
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
                            for (uint32_t slot = 1u; slot < RenderDrawItem::kMaxCustomMaterialTextures; ++slot) {
                                id<MTLTexture> ctex = white_tex_;
                                if (pe.is_custom && item.custom_texture_ids[slot].IsValid()) {
                                    auto ct = texture_cache_.find(item.custom_texture_ids[slot]);
                                    if (ct != texture_cache_.end() && ct->second) ctex = ct->second;
                                }
                                ti.custom_tex[slot] = registerBindlessTex(ctex);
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
                            auto ensureSharedBuf = [&](__strong id<MTLBuffer>& buf, size_t need) {
                                if (!buf || buf.length < need) {
                                    buf = [device_ newBufferWithLength:std::max<size_t>(need, 4096u)
                                                               options:MTLResourceStorageModeShared];
                                }
                            };
                            ensureSharedBuf(indirect_records_buf_, indirect_draw_count * sizeof(GpuIndirectDrawRecord));
                            ensureSharedBuf(indirect_mesh_refs_buf_, indirect_draw_count * sizeof(GpuIndirectMeshRefGpu));
                            ensureSharedBuf(indirect_uniforms_buf_, indirect_draw_count * sizeof(GpuDrawUniforms));
                            ensureSharedBuf(indirect_tex_indices_buf_, indirect_draw_count * sizeof(GpuIndirectTexIndicesGpu));
                            ensureSharedBuf(indirect_custom_params_buf_, indirect_draw_count * sizeof(GpuCustomMaterialParams));
                            ensureSharedBuf(indirect_tex_arg_buf_, std::max<size_t>(indirect_tex_handles_scratch_.size(), 1u) * sizeof(uint64_t));
                            ensureSharedBuf(indirect_counts_buf_, 4u * sizeof(uint32_t));
                            if (!mpc_uniforms_buf_) {
                                mpc_uniforms_buf_ = [device_ newBufferWithBytes:&mpc_uniforms_
                                                                        length:sizeof(GpuMpcUniforms)
                                                                       options:MTLResourceStorageModeShared];
                            } else {
                                std::memcpy([mpc_uniforms_buf_ contents], &mpc_uniforms_, sizeof(GpuMpcUniforms));
                            }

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
                                uint32_t cluster_info[4];
                                VsmGpuUniformsGpu vsm_u;
                                GpuPointShadowInfo point_shadow_u;
                                SurfaceCacheGpuUniformsGpu surface_cache_u;
                                GpuRvtUniforms rvt_u;
                            };
                            ensureSharedBuf(indirect_scene_args_buf_, sizeof(IndirectSceneArgsGpu));

                            std::memcpy([indirect_records_buf_ contents], indirect_records_scratch_.data(),
                                        indirect_draw_count * sizeof(GpuIndirectDrawRecord));
                            std::memcpy([indirect_mesh_refs_buf_ contents], indirect_mesh_refs_scratch_.data(),
                                        indirect_draw_count * sizeof(GpuIndirectMeshRefGpu));
                            std::memcpy([indirect_uniforms_buf_ contents], indirect_uniforms_scratch_.data(),
                                        indirect_draw_count * sizeof(GpuDrawUniforms));
                            std::memcpy([indirect_tex_indices_buf_ contents], indirect_tex_indices_scratch_.data(),
                                        indirect_draw_count * sizeof(GpuIndirectTexIndicesGpu));
                            std::memcpy([indirect_custom_params_buf_ contents], indirect_custom_params_scratch_.data(),
                                        indirect_draw_count * sizeof(GpuCustomMaterialParams));
                            std::memcpy([indirect_tex_arg_buf_ contents], indirect_tex_handles_scratch_.data(),
                                        indirect_tex_handles_scratch_.size() * sizeof(uint64_t));

                            uint32_t zeros[4] = {0u, 0u, 0u, 0u};
                            std::memcpy([indirect_counts_buf_ contents], zeros, sizeof(zeros));
                            if (indirect_occluded_cnt_buf_) {
                                std::memcpy([indirect_occluded_cnt_buf_ contents], zeros, sizeof(zeros));
                            }

                            id<MTLTexture> ind_point_shadow = (point_shadow_cnt > 0u && point_shadow_cube_tex_)
                                ? point_shadow_cube_tex_ : dummy_point_shadow_cube_tex_;
                            const bool ind_sc_active = (surface_cache_u_.bounds_min[3] > 0.5f) && (probe_sh_tex_[0] != nil);
                            id<MTLTexture> ind_ibl = sky_ibl_cubemap_ ? sky_ibl_cubemap_ : white_tex_;
                            id<MTLTexture> ind_brdf = brdf_lut_tex_ ? brdf_lut_tex_ : white_tex_;
                            id<MTLTexture> ind_sh0 = ind_sc_active ? probe_sh_tex_[0] : dummy_probe_sh0_tex_;
                            id<MTLTexture> ind_sh1 = ind_sc_active ? probe_sh_tex_[1] : dummy_probe_sh_zero_tex_;
                            id<MTLTexture> ind_sh2 = ind_sc_active ? probe_sh_tex_[2] : dummy_probe_sh_zero_tex_;
                            id<MTLTexture> ind_sh3 = ind_sc_active ? probe_sh_tex_[3] : dummy_probe_sh_zero_tex_;

                            IndirectSceneArgsGpu sargs{};
                            sargs.clustered_lights = clustered_lights_buf_ ? clustered_lights_buf_.gpuAddress : 0ULL;
                            sargs.cluster_grid = cluster_grid_buf_ ? cluster_grid_buf_.gpuAddress : 0ULL;
                            sargs.cluster_indices = cluster_indices_buf_ ? cluster_indices_buf_.gpuAddress : 0ULL;
                            sargs.vsm_page_table = active_vsm_pt_buf ? active_vsm_pt_buf.gpuAddress : 0ULL;
                            sargs.bindless_tex = indirect_tex_arg_buf_.gpuAddress;
                            sargs.tex_indices = indirect_tex_indices_buf_.gpuAddress;
                            sargs.custom_params = indirect_custom_params_buf_.gpuAddress;
                            sargs.mpc_ptr = mpc_uniforms_buf_ ? mpc_uniforms_buf_.gpuAddress : 0ULL;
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
                            std::memcpy(sargs.cluster_info, cluster_info_u, sizeof(cluster_info_u));
                            sargs.vsm_u = vsm_u;
                            sargs.point_shadow_u = point_shadow_info_;
                            sargs.surface_cache_u = surface_cache_u_;
                            sargs.rvt_u = rvt_u_;
                            std::memcpy([indirect_scene_args_buf_ contents], &sargs, sizeof(sargs));

                            // Ensure all 14 bindless scene + RVT textures stay resident during indirect command execution
                            for (id<MTLTexture> stex : {shadow_depth_tex_, local_shadow_depth_tex_, white_tex_,
                                                        dummy_vsm_atlas_tex_, active_vsm_atlas, ind_ibl, ind_brdf,
                                                        ind_point_shadow, ind_sh0, ind_sh1, ind_sh2, ind_sh3,
                                                        active_rvt_pt, active_rvt_atlas}) {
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

                                IndirectCullUniformsExGpu cu{};
                                std::memcpy(cu.frustum_planes, frame_frustum, sizeof(frame_frustum));
                                cu.view_proj = frame.view_proj;
                                cu.screen_dims[0] = static_cast<float>(render_w_);
                                cu.screen_dims[1] = static_cast<float>(render_h_);
                                cu.screen_dims[2] = static_cast<float>(hiz_mip_count_);
                                cu.screen_dims[3] = 0.0f;
                                cu.record_count = indirect_draw_count;
                                cu.hiz_enabled = (taa_initialized_ && hiz_valid_ && hiz_tex_) ? 1u : 0u;
                                phase2_cull_u = cu;

                                id<MTLComputeCommandEncoder> icenc = [cb computeCommandEncoder];
                                [icenc setComputePipelineState:indirect_encode_pbr_pso_];
                                [icenc setBuffer:indirect_records_buf_ offset:0 atIndex:0];
                                [icenc setBuffer:indirect_mesh_refs_buf_ offset:0 atIndex:1];
                                [icenc setBuffer:indirect_uniforms_buf_ offset:0 atIndex:2];
                                [icenc setBytes:&cu length:sizeof(cu) atIndex:3];
                                [icenc setBuffer:frame_cb_buf_ offset:0 atIndex:4];
                                [icenc setBuffer:indirect_scene_args_buf_ offset:0 atIndex:5];
                                [icenc setBuffer:indirect_counts_buf_ offset:0 atIndex:6];
                                [icenc setBuffer:indirect_encode_arg_buf_ offset:0 atIndex:7];
                                [icenc setBuffer:indirect_occluded_buf_ offset:0 atIndex:8];
                                [icenc setBuffer:indirect_occluded_cnt_buf_ offset:0 atIndex:9];
                                [icenc setTexture:(hiz_tex_ ? hiz_tex_ : white_tex_) atIndex:0];
                                [icenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                                [icenc useResource:indirect_cmd_buf_ usage:MTLResourceUsageWrite];
                                NSUInteger tg = std::min<NSUInteger>(indirect_encode_pbr_pso_.maxTotalThreadsPerThreadgroup, 64);
                                [icenc dispatchThreads:MTLSizeMake(indirect_draw_count, 1, 1)
                                 threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                                [icenc endEncoding];

                                last_gpu_driven_stats_.indirect_submitted = indirect_draw_count;
                                last_gpu_driven_stats_.indirect_buckets = static_cast<uint32_t>(indirect_buckets.size());
                                last_gpu_driven_stats_.persistent_scene_slots = static_cast<uint32_t>(persistent_scene_slots_.size());
                            } else {
                                indirect_draw_count = 0u;
                                indirect_buckets.clear();
                                std::fill(handled_by_indirect.begin(), handled_by_indirect.end(), 0u);
                            }
                        }
                    }
                }

                // Pre-Pass2a GPU Compute Cluster-Group Meshlet Compaction -> drawMeshThreadgroupsWithIndirectBuffer
                struct CompactedMeshletDraw {
                    GpuMeshletDrawParamsGpu mp{};
                    id<MTLBuffer> vis_ids_buf = nil;
                    id<MTLBuffer> vis_args_buf = nil;
                    uint32_t group_count = 0u;
                };
                std::vector<int32_t> meshlet_compact_slot(draws.size(), -1);
                std::vector<CompactedMeshletDraw> compacted_meshlet_draws;
                if (meshlet_cull_compact_pso_ && meshlet_pbr_pso_) {
                    uint32_t max_meshlets_per_pass = 12000u;
                    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.MaxMeshletsPerPass"))) {
                        max_meshlets_per_pass = static_cast<uint32_t>(std::clamp(cv->GetInt(), 1024, 32768));
                    }
                    uint32_t budget_used = 0u;
                    float err_px_global = 1.0f;
                    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.ScreenErrorPx"))) {
                        err_px_global = std::clamp(cv->GetFloat(), 0.25f, 16.0f);
                    }
                    for (size_t di = 0; di < draws.size() && compacted_meshlet_draws.size() < 64u; ++di) {
                        const auto& item = draws[di];
                        if (item.shadow_only || item.translucent || handled_by_indirect[di] || !item.use_meshlet_shader) continue;
                        auto mit = meshlet_cache_.find(item.mesh_id);
                        if (mit == meshlet_cache_.end() || mit->second.meshlet_count == 0u || !mit->second.vbuf || !mit->second.group_buf) continue;
                        const auto& mc = mit->second;
                        if (budget_used >= max_meshlets_per_pass) break;
                        const uint32_t draw_cap = std::min(mc.meshlet_count, max_meshlets_per_pass - budget_used);
                        if (draw_cap == 0u) break;
                        budget_used += draw_cap;

                        const size_t slot_idx = compacted_meshlet_draws.size();
                        if (slot_idx >= meshlet_vis_ids_pool_.size()) {
                            meshlet_vis_ids_pool_.push_back([device_ newBufferWithLength:16384u * sizeof(uint32_t) options:MTLResourceStorageModePrivate]);
                            meshlet_vis_args_pool_.push_back([device_ newBufferWithLength:4u * sizeof(uint32_t) options:MTLResourceStorageModeShared]);
                        }
                        id<MTLBuffer> vids = meshlet_vis_ids_pool_[slot_idx];
                        id<MTLBuffer> vargs = meshlet_vis_args_pool_[slot_idx];
                        if (!vids || !vargs) continue;

                        uint32_t init_args[4] = {0u, 0u, 1u, 1u};
                        std::memcpy([vargs contents], init_args, sizeof(init_args));

                        const GpuDrawUniforms& u = item.uniforms;
                        auto colLen = [&](int c) {
                            float x = u.model.m[c * 4 + 0], y = u.model.m[c * 4 + 1], z = u.model.m[c * 4 + 2];
                            return std::sqrt(x * x + y * y + z * z);
                        };
                        const float max_s = std::max({colLen(0), colLen(1), colLen(2), 1e-4f});
                        CompactedMeshletDraw cmd{};
                        std::memcpy(cmd.mp.frustum_planes, frame_frustum, sizeof(frame_frustum));
                        cmd.mp.lod_params[0] = err_px_global;
                        cmd.mp.lod_params[1] = proj_y_scale;
                        cmd.mp.lod_params[2] = static_cast<float>(height_);
                        cmd.mp.lod_params[3] = max_s;
                        const float lcx = mc.local_bound_center[0], lcy = mc.local_bound_center[1], lcz = mc.local_bound_center[2];
                        cmd.mp.object_bound[0] = u.model.m[0] * lcx + u.model.m[4] * lcy + u.model.m[8] * lcz + u.model.m[12];
                        cmd.mp.object_bound[1] = u.model.m[1] * lcx + u.model.m[5] * lcy + u.model.m[9] * lcz + u.model.m[13];
                        cmd.mp.object_bound[2] = u.model.m[2] * lcx + u.model.m[6] * lcy + u.model.m[10] * lcz + u.model.m[14];
                        cmd.mp.object_bound[3] = mc.local_bound_radius * max_s;
                        cmd.mp.meshlet_count = mc.meshlet_count;
                        cmd.mp.hiz_enabled = (taa_initialized_ && hiz_valid_ && hiz_tex_) ? 1u : 0u;
                        cmd.mp.hiz_mip_count = hiz_mip_count_;
                        cmd.mp.cull_flags = 2u; // bit1 = consume compacted visible_meshlet_ids via indirect dispatch
                        cmd.mp.group_count = mc.group_count;
                        cmd.mp.max_visible_meshlets = std::min(draw_cap, 16384u);
                        cmd.vis_ids_buf = vids;
                        cmd.vis_args_buf = vargs;
                        cmd.group_count = mc.group_count;
                        meshlet_compact_slot[di] = static_cast<int32_t>(slot_idx);
                        compacted_meshlet_draws.push_back(cmd);
                    }
                    if (!compacted_meshlet_draws.empty()) {
                        id<MTLComputeCommandEncoder> mcenc = [cb computeCommandEncoder];
                        [mcenc setComputePipelineState:meshlet_cull_compact_pso_];
                        [mcenc setBuffer:frame_cb_buf_ offset:0 atIndex:2];
                        [mcenc setTexture:(hiz_tex_ ? hiz_tex_ : white_tex_) atIndex:0];
                        [mcenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                        NSUInteger mtg = std::min<NSUInteger>(meshlet_cull_compact_pso_.maxTotalThreadsPerThreadgroup, 64);
                        for (size_t di = 0; di < draws.size(); ++di) {
                            int32_t sidx = meshlet_compact_slot[di];
                            if (sidx < 0) continue;
                            const auto& cmd = compacted_meshlet_draws[static_cast<size_t>(sidx)];
                            const auto& mc = meshlet_cache_[draws[di].mesh_id];
                            [mcenc setBuffer:mc.meshlet_buf offset:0 atIndex:0];
                            [mcenc setBuffer:mc.group_buf offset:0 atIndex:1];
                            [mcenc setBytes:&draws[di].uniforms length:sizeof(GpuDrawUniforms) atIndex:3];
                            [mcenc setBytes:&cmd.mp length:sizeof(GpuMeshletDrawParamsGpu) atIndex:4];
                            [mcenc setBuffer:cmd.vis_ids_buf offset:0 atIndex:5];
                            [mcenc setBuffer:cmd.vis_args_buf offset:0 atIndex:6];
                            [mcenc dispatchThreads:MTLSizeMake(mc.meshlet_count, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(mtg, 1, 1)];
                        }
                        [mcenc endEncoding];
                    }
                }

                auto encodeGeomSubpass = [&](id<MTLRenderCommandEncoder> enc, bool wantTrans,
                                             id<MTLTexture> sceneColTex, id<MTLTexture> sceneDepthTex) {
                    id<MTLRenderPipelineState> stdPSO = wantTrans ? pbr_translucent_pso_ : pbr_opaque_pso_;
                    id<MTLRenderPipelineState> instPSO = wantTrans ? pbr_instanced_translucent_pso_ : pbr_instanced_opaque_pso_;
                    id<MTLRenderPipelineState> activePSO = stdPSO;
                    [enc setRenderPipelineState:activePSO];
                    [enc setDepthStencilState:wantTrans ? depth_readonly_ : depth_opaque_];
                    [enc setVertexBuffer:frame_cb_buf_ offset:0 atIndex:1];
                    [enc setVertexBytes:&mpc_uniforms_ length:sizeof(mpc_uniforms_) atIndex:10];
                    [enc setFragmentBuffer:frame_cb_buf_ offset:0 atIndex:0];
                    [enc setFragmentBuffer:clustered_lights_buf_ offset:0 atIndex:2];
                    [enc setFragmentBuffer:cluster_grid_buf_ offset:0 atIndex:3];
                    [enc setFragmentBuffer:cluster_indices_buf_ offset:0 atIndex:4];
                    [enc setFragmentBytes:cluster_info_u length:sizeof(cluster_info_u) atIndex:5];
                    id<MTLTexture> active_point_shadow = (point_shadow_cnt > 0u && point_shadow_cube_tex_)
                        ? point_shadow_cube_tex_ : dummy_point_shadow_cube_tex_;
                    const bool sc_active = (surface_cache_u_.bounds_min[3] > 0.5f) && (probe_sh_tex_[0] != nil);
                    [enc setFragmentBuffer:active_vsm_pt_buf offset:0 atIndex:6];
                    [enc setFragmentBytes:&vsm_u length:sizeof(vsm_u) atIndex:7];
                    [enc setFragmentBytes:&point_shadow_info_ length:sizeof(point_shadow_info_) atIndex:8];
                    [enc setFragmentBytes:&surface_cache_u_ length:sizeof(surface_cache_u_) atIndex:9];
                    [enc setFragmentBytes:&mpc_uniforms_ length:sizeof(mpc_uniforms_) atIndex:10];
                    [enc setFragmentTexture:shadow_depth_tex_ atIndex:1];
                    [enc setFragmentTexture:local_shadow_depth_tex_ atIndex:4];
                    [enc setFragmentTexture:sceneColTex atIndex:5];
                    [enc setFragmentTexture:sceneDepthTex atIndex:6];
                    [enc setFragmentTexture:active_vsm_atlas atIndex:7];
                    [enc setFragmentTexture:(sky_ibl_cubemap_ ? sky_ibl_cubemap_ : white_tex_) atIndex:8];
                    [enc setFragmentTexture:(brdf_lut_tex_ ? brdf_lut_tex_ : white_tex_) atIndex:9];
                    for (NSUInteger s = 10; s <= 16; ++s) {
                        [enc setFragmentTexture:white_tex_ atIndex:s];
                    }
                    [enc setFragmentTexture:active_point_shadow atIndex:17];
                    [enc setFragmentTexture:(sc_active ? probe_sh_tex_[0] : dummy_probe_sh0_tex_) atIndex:18];
                    [enc setFragmentTexture:(sc_active ? probe_sh_tex_[1] : dummy_probe_sh_zero_tex_) atIndex:19];
                    [enc setFragmentTexture:(sc_active ? probe_sh_tex_[2] : dummy_probe_sh_zero_tex_) atIndex:20];
                    [enc setFragmentTexture:(sc_active ? probe_sh_tex_[3] : dummy_probe_sh_zero_tex_) atIndex:21];
                    [enc setFragmentSamplerState:linear_sampler_ atIndex:0];

                    // Execute GPU-Driven PSO-Bucketed Indirect Command Buffer batches for standard & custom opaque materials
                    if (!wantTrans && indirect_draw_count > 0u && !indirect_buckets.empty() && indirect_cmd_buf_) {
                        [enc setDepthStencilState:depth_opaque_];
                        [enc useResource:frame_cb_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
                        [enc useResource:indirect_uniforms_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
                        [enc useResource:indirect_scene_args_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        [enc useResource:indirect_tex_arg_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        [enc useResource:indirect_tex_indices_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        if (indirect_custom_params_buf_) [enc useResource:indirect_custom_params_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        if (mpc_uniforms_buf_) [enc useResource:mpc_uniforms_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                        if (clustered_lights_buf_) [enc useResource:clustered_lights_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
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
                        // Re-bind shared direct-path state for any remaining meshlet / instanced / custom-PSO draws
                        [enc setRenderPipelineState:stdPSO];
                        activePSO = stdPSO;
                        [enc setVertexBuffer:frame_cb_buf_ offset:0 atIndex:1];
                        [enc setVertexBytes:&mpc_uniforms_ length:sizeof(mpc_uniforms_) atIndex:10];
                        [enc setFragmentBuffer:frame_cb_buf_ offset:0 atIndex:0];
                        [enc setFragmentBuffer:clustered_lights_buf_ offset:0 atIndex:2];
                        [enc setFragmentBuffer:cluster_grid_buf_ offset:0 atIndex:3];
                        [enc setFragmentBuffer:cluster_indices_buf_ offset:0 atIndex:4];
                        [enc setFragmentBytes:cluster_info_u length:sizeof(cluster_info_u) atIndex:5];
                        [enc setFragmentBuffer:active_vsm_pt_buf offset:0 atIndex:6];
                        [enc setFragmentBytes:&vsm_u length:sizeof(vsm_u) atIndex:7];
                        [enc setFragmentBytes:&point_shadow_info_ length:sizeof(point_shadow_info_) atIndex:8];
                        [enc setFragmentBytes:&surface_cache_u_ length:sizeof(surface_cache_u_) atIndex:9];
                        [enc setFragmentBytes:&mpc_uniforms_ length:sizeof(mpc_uniforms_) atIndex:10];
                    }

                    uint32_t pass_meshlet_budget_used = 0u;
                    uint32_t max_meshlets_per_pass = 12000u;
                    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.MaxMeshletsPerPass"))) {
                        max_meshlets_per_pass = static_cast<uint32_t>(std::clamp(cv->GetInt(), 1024, 32768));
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
                                u.material_params[3] = 1.f;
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

                        // Metal 3 Hardware Mesh Shader path ([[object]] + [[mesh]] + pbr_fs OR custom_pbr_fs!)
                        // Prefer pre-compacted cluster-group indirect dispatch (drawMeshThreadgroupsWithIndirectBuffer) with TBDR safety cap.
                        if (!wantTrans && item.use_meshlet_shader && meshlet_pbr_pso_) {
                            auto mit = meshlet_cache_.find(item.mesh_id);
                            const int32_t cslot = meshlet_compact_slot[di];
                            const bool use_compact_indirect = (cslot >= 0 && static_cast<size_t>(cslot) < compacted_meshlet_draws.size());
                            if (mit != meshlet_cache_.end() && mit->second.meshlet_count > 0 && mit->second.vbuf &&
                                (use_compact_indirect || pass_meshlet_budget_used + mit->second.meshlet_count <= max_meshlets_per_pass)) {
                                if (@available(macOS 13.0, *)) {
                                    const auto& mc = mit->second;
                                    if (!use_compact_indirect) pass_meshlet_budget_used += mc.meshlet_count;
                                    id<MTLRenderPipelineState> wantMeshPSO = meshlet_pbr_pso_;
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
                                                u.material_params[3] = 1.f;
                                            }
                                        }
                                        for (uint32_t slot = 1; slot < RenderDrawItem::kMaxCustomMaterialTextures; ++slot) {
                                            id<MTLTexture> ctex = white_tex_;
                                            if (item.custom_texture_ids[slot].IsValid()) {
                                                auto ct = texture_cache_.find(item.custom_texture_ids[slot]);
                                                if (ct != texture_cache_.end() && ct->second) ctex = ct->second;
                                            }
                                            [enc setFragmentTexture:ctex atIndex:static_cast<NSUInteger>(9u + slot)];
                                        }
                                        last_gpu_driven_stats_.meshlet_custom_pso_draws++;
                                    }
                                    last_gpu_driven_stats_.meshlet_draws_submitted++;
                                    GpuMeshletDrawParamsGpu mp{};
                                    if (use_compact_indirect) {
                                        mp = compacted_meshlet_draws[static_cast<size_t>(cslot)].mp;
                                        last_gpu_driven_stats_.meshlet_groups_tested += std::max(1u, mc.group_count);
                                        last_gpu_driven_stats_.meshlet_indirect_dispatches++;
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
                                        mp.lod_params[2] = static_cast<float>(height_);
                                        mp.lod_params[3] = max_s;
                                        const float lcx = mc.local_bound_center[0];
                                        const float lcy = mc.local_bound_center[1];
                                        const float lcz = mc.local_bound_center[2];
                                        mp.object_bound[0] = u.model.m[0] * lcx + u.model.m[4] * lcy + u.model.m[8] * lcz + u.model.m[12];
                                        mp.object_bound[1] = u.model.m[1] * lcx + u.model.m[5] * lcy + u.model.m[9] * lcz + u.model.m[13];
                                        mp.object_bound[2] = u.model.m[2] * lcx + u.model.m[6] * lcy + u.model.m[10] * lcz + u.model.m[14];
                                        mp.object_bound[3] = mc.local_bound_radius * max_s;
                                        mp.meshlet_count = mc.meshlet_count;
                                        mp.hiz_enabled = (taa_initialized_ && hiz_valid_ && hiz_tex_) ? 1u : 0u;
                                        mp.hiz_mip_count = hiz_mip_count_;
                                        mp.cull_flags = 0u;
                                        mp.group_count = mc.group_count;
                                        mp.max_visible_meshlets = mc.meshlet_count;
                                    }

                                    [enc setObjectBuffer:mc.meshlet_buf offset:0 atIndex:0];
                                    [enc setObjectBuffer:frame_cb_buf_ offset:0 atIndex:1];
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
                                    [enc setMeshBuffer:frame_cb_buf_ offset:0 atIndex:4];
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
                            }
                        }

                        CachedMeshBuffers* mb = ResolveMesh(item);
                        if (!mb || !mb->vbuf || !mb->ibuf) continue;

                        bool isInst = (item.instance_models != nullptr && item.instance_count > 1);
                        bool usingCustomPso = false;
                        id<MTLRenderPipelineState> wantPSO = isInst ? instPSO : stdPSO;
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
                            [enc setVertexBuffer:frame_cb_buf_ offset:0 atIndex:1];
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
                                    u.material_params[3] = 1.f;
                                }
                            }
                            for (uint32_t slot = 1; slot < RenderDrawItem::kMaxCustomMaterialTextures; ++slot) {
                                id<MTLTexture> ctex = white_tex_;
                                if (item.custom_texture_ids[slot].IsValid()) {
                                    auto ct = texture_cache_.find(item.custom_texture_ids[slot]);
                                    if (ct != texture_cache_.end() && ct->second) ctex = ct->second;
                                }
                                [enc setFragmentTexture:ctex atIndex:static_cast<NSUInteger>(9u + slot)];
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

                        if (isInst) {
                            [enc setVertexBuffer:instance_ring_buf_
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
                    rpd.depthAttachment.texture = depth_tex_;
                    rpd.depthAttachment.loadAction = MTLLoadActionClear;
                    rpd.depthAttachment.storeAction = MTLStoreActionStore;
                    rpd.depthAttachment.clearDepth = 1.0;

                    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
                    [enc setRenderPipelineState:sky_pso_];
                    [enc setDepthStencilState:depth_none_];
                    [enc setFragmentBuffer:frame_cb_buf_ offset:0 atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

                    encodeGeomSubpass(enc, false, white_tex_, dummy_vsm_atlas_tex_);
                    [enc endEncoding];
                }

                // 2A-VisBuf: Wave 7 Track 3 Hardware Visibility Buffer + Compute Micro-Triangle Rasterizer
                if (!visbuf_draws_cpu.empty() && vb_tot_verts > 0u && vb_tot_meshlets > 0u) {
                    auto ensureVbBuf = [&](__strong id<MTLBuffer>& buf, size_t bytes, MTLResourceOptions opts) {
                        if (!buf || buf.length < bytes) {
                            buf = [device_ newBufferWithLength:std::max<size_t>(bytes, 256u) options:opts];
                        }
                    };
                    ensureVbBuf(visbuf_draws_buf_, visbuf_draws_cpu.size() * sizeof(GpuVisBufDrawDescCpu), MTLResourceStorageModeShared);
                    std::memcpy([visbuf_draws_buf_ contents], visbuf_draws_cpu.data(), visbuf_draws_cpu.size() * sizeof(GpuVisBufDrawDescCpu));
                    ensureVbBuf(visbuf_sw_tasks_buf_, std::max<size_t>(1u, visbuf_sw_tasks_cpu.size()) * sizeof(GpuVisBufSwTaskCpu), MTLResourceStorageModeShared);
                    if (!visbuf_sw_tasks_cpu.empty()) {
                        std::memcpy([visbuf_sw_tasks_buf_ contents], visbuf_sw_tasks_cpu.data(), visbuf_sw_tasks_cpu.size() * sizeof(GpuVisBufSwTaskCpu));
                    }
                    ensureVbBuf(visbuf_all_verts_buf_, vb_tot_verts * sizeof(GpuVertex), MTLResourceStorageModePrivate);
                    ensureVbBuf(visbuf_all_meshlets_buf_, vb_tot_meshlets * sizeof(FVioMeshlet), MTLResourceStorageModePrivate);
                    ensureVbBuf(visbuf_all_mverts_buf_, std::max<size_t>(1u, vb_tot_mverts) * sizeof(uint32_t), MTLResourceStorageModePrivate);
                    ensureVbBuf(visbuf_all_mtris_buf_, std::max<size_t>(1u, vb_tot_mtris) * sizeof(uint8_t), MTLResourceStorageModePrivate);
                    std::memset([visbuf_stats_buf_ contents], 0, 16u);

                    // 1. GPU-to-GPU blit concatenate unique meshlet meshes
                    {
                        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                        for (const auto& um : visbuf_unique_meshes) {
                            [blit copyFromBuffer:um.mesh->vbuf sourceOffset:0 toBuffer:visbuf_all_verts_buf_
                               destinationOffset:static_cast<NSUInteger>(um.vert_off) * sizeof(GpuVertex)
                                            size:static_cast<NSUInteger>(um.mesh->vert_count) * sizeof(GpuVertex)];
                            [blit copyFromBuffer:um.mesh->meshlet_buf sourceOffset:0 toBuffer:visbuf_all_meshlets_buf_
                               destinationOffset:static_cast<NSUInteger>(um.meshlet_off) * sizeof(FVioMeshlet)
                                            size:static_cast<NSUInteger>(um.mesh->meshlet_count) * sizeof(FVioMeshlet)];
                            if (um.mesh->meshlet_vert_count > 0u) {
                                [blit copyFromBuffer:um.mesh->meshlet_vert_buf sourceOffset:0 toBuffer:visbuf_all_mverts_buf_
                                   destinationOffset:static_cast<NSUInteger>(um.mvert_off) * sizeof(uint32_t)
                                                size:static_cast<NSUInteger>(um.mesh->meshlet_vert_count) * sizeof(uint32_t)];
                            }
                            if (um.mesh->meshlet_tri_count > 0u) {
                                [blit copyFromBuffer:um.mesh->meshlet_tri_buf sourceOffset:0 toBuffer:visbuf_all_mtris_buf_
                                   destinationOffset:static_cast<NSUInteger>(um.mtri_off) * sizeof(uint8_t)
                                                size:static_cast<NSUInteger>(um.mesh->meshlet_tri_count) * sizeof(uint8_t)];
                            }
                        }
                        [blit endEncoding];
                    }

                    GpuVisBufParamsCpu vp{};
                    vp.width = static_cast<uint32_t>(render_w_);
                    vp.height = static_cast<uint32_t>(render_h_);
                    vp.sw_task_count = static_cast<uint32_t>(visbuf_sw_tasks_cpu.size());
                    vp.draw_count = static_cast<uint32_t>(visbuf_draws_cpu.size());
                    vp.cluster_light_count = clustered_light_count_;
                    vp.tiles_x = (vp.width + 15u) / 16u;
                    vp.tiles_y = (vp.height + 15u) / 16u;
                    vp.flags = (visbuf_tile_classify_enabled_ ? 1u : 0u) | (visbuf_depth_resolve_enabled_ ? 2u : 0u);

                    ensureVbBuf(visbuf_tile_masks_buf_, static_cast<size_t>(vp.tiles_x) * vp.tiles_y * sizeof(uint32_t), MTLResourceStorageModePrivate);
                    ensureVbBuf(visbuf_tex_arg_buf_, 32u * sizeof(uint64_t), MTLResourceStorageModeShared);
                    if (@available(macOS 13.0, *)) {
                        uint64_t tex_ids[32];
                        const uint64_t white_id = white_tex_.gpuResourceID._impl;
                        for (size_t ti = 0; ti < 32u; ++ti) {
                            tex_ids[ti] = (ti < visbuf_tex_table.size() && visbuf_tex_table[ti])
                                ? visbuf_tex_table[ti].gpuResourceID._impl : white_id;
                        }
                        std::memcpy([visbuf_tex_arg_buf_ contents], tex_ids, sizeof(tex_ids));
                    }

                    // 2. Clear SW atomic depth + visibility ID buffers
                    {
                        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                        [ce setComputePipelineState:visbuf_clear_pso_];
                        [ce setBytes:&vp length:sizeof(vp) atIndex:0];
                        [ce setBuffer:visbuf_sw_depth_buf_ offset:0 atIndex:1];
                        [ce setBuffer:visbuf_sw_vis_buf_ offset:0 atIndex:2];
                        [ce dispatchThreads:MTLSizeMake(vp.width, vp.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        [ce endEncoding];
                    }

                    // 3. Hardware Visibility Buffer pass for large meshlets -> visbuf_hw_id_tex_ (R32Uint) + depth_tex_
                    {
                        MTLRenderPassDescriptor* vbpd = [MTLRenderPassDescriptor renderPassDescriptor];
                        vbpd.colorAttachments[0].texture = visbuf_hw_id_tex_;
                        vbpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                        vbpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                        vbpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                        vbpd.depthAttachment.texture = depth_tex_;
                        vbpd.depthAttachment.loadAction = MTLLoadActionLoad;
                        vbpd.depthAttachment.storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> venc = [cb renderCommandEncoderWithDescriptor:vbpd];
                        [venc setRenderPipelineState:visbuf_hw_pso_];
                        [venc setDepthStencilState:depth_opaque_];
                        [venc setVertexBuffer:frame_cb_buf_ offset:0 atIndex:1];
                        for (const auto& ht : visbuf_hw_tasks_cpu) {
                            VisBufHwPushCpu push{};
                            push.model = ht.model;
                            push.draw_idx = ht.draw_idx;
                            push.local_meshlet_idx = ht.local_meshlet_idx;
                            [venc setVertexBuffer:ht.mesh->vbuf offset:0 atIndex:0];
                            [venc setVertexBytes:&push length:sizeof(push) atIndex:2];
                            [venc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                             indexCount:ht.tri_count * 3u
                                              indexType:MTLIndexTypeUInt32
                                            indexBuffer:ht.mesh->hw_ibuf
                                      indexBufferOffset:static_cast<NSUInteger>(ht.first_tri) * sizeof(uint32_t)];
                        }
                        [venc endEncoding];
                    }

                    // 4. Compute Software Micro-Triangle Rasterizer for sub-pixel/small meshlets
                    if (!visbuf_sw_tasks_cpu.empty()) {
                        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                        [ce setComputePipelineState:visbuf_sw_raster_pso_];
                        [ce setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                        [ce setBytes:&vp length:sizeof(vp) atIndex:1];
                        [ce setBuffer:visbuf_draws_buf_ offset:0 atIndex:2];
                        [ce setBuffer:visbuf_sw_tasks_buf_ offset:0 atIndex:3];
                        [ce setBuffer:visbuf_all_meshlets_buf_ offset:0 atIndex:4];
                        [ce setBuffer:visbuf_all_mverts_buf_ offset:0 atIndex:5];
                        [ce setBuffer:visbuf_all_mtris_buf_ offset:0 atIndex:6];
                        [ce setBuffer:visbuf_all_verts_buf_ offset:0 atIndex:7];
                        [ce setBuffer:visbuf_sw_depth_buf_ offset:0 atIndex:8];
                        [ce setBuffer:visbuf_sw_vis_buf_ offset:0 atIndex:9];
                        [ce setBuffer:visbuf_stats_buf_ offset:0 atIndex:10];
                        [ce dispatchThreadgroups:MTLSizeMake(vp.sw_task_count, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [ce endEncoding];
                    }

                    // 5. Wave 8 Track 3: 16x16 Uber-Material Tile Classification
                    if (visbuf_tile_classify_enabled_ && visbuf_classify_pso_ && visbuf_tile_masks_buf_) {
                        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                        [ce setComputePipelineState:visbuf_classify_pso_];
                        [ce setBytes:&vp length:sizeof(vp) atIndex:0];
                        [ce setBuffer:visbuf_draws_buf_ offset:0 atIndex:1];
                        [ce setBuffer:visbuf_sw_depth_buf_ offset:0 atIndex:2];
                        [ce setBuffer:visbuf_sw_vis_buf_ offset:0 atIndex:3];
                        [ce setBuffer:visbuf_tile_masks_buf_ offset:0 atIndex:4];
                        [ce setBuffer:visbuf_stats_buf_ offset:0 atIndex:5];
                        [ce setTexture:visbuf_hw_id_tex_ atIndex:0];
                        [ce setTexture:depth_tex_ atIndex:1];
                        [ce dispatchThreadgroups:MTLSizeMake(vp.tiles_x, vp.tiles_y, 1)
                           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        [ce endEncoding];
                    }

                    // 6. Full-screen Uber-Material Deferred Resolve (Bindless Textures + CSM Shadows + Clustered Lights + Depth Resolve)
                    {
                        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                        [ce setComputePipelineState:visbuf_shade_pso_];
                        [ce setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                        [ce setBytes:&vp length:sizeof(vp) atIndex:1];
                        [ce setBuffer:visbuf_draws_buf_ offset:0 atIndex:2];
                        [ce setBuffer:visbuf_all_meshlets_buf_ offset:0 atIndex:3];
                        [ce setBuffer:visbuf_all_mverts_buf_ offset:0 atIndex:4];
                        [ce setBuffer:visbuf_all_mtris_buf_ offset:0 atIndex:5];
                        [ce setBuffer:visbuf_all_verts_buf_ offset:0 atIndex:6];
                        [ce setBuffer:visbuf_sw_depth_buf_ offset:0 atIndex:7];
                        [ce setBuffer:visbuf_sw_vis_buf_ offset:0 atIndex:8];
                        [ce setBuffer:visbuf_stats_buf_ offset:0 atIndex:9];
                        [ce setBuffer:visbuf_tex_arg_buf_ offset:0 atIndex:10];
                        [ce setBuffer:clustered_lights_buf_ offset:0 atIndex:11];
                        [ce setBuffer:cluster_grid_buf_ offset:0 atIndex:12];
                        [ce setBuffer:cluster_indices_buf_ offset:0 atIndex:13];
                        for (id<MTLTexture> bt : visbuf_tex_table) {
                            if (bt) [ce useResource:bt usage:MTLResourceUsageRead];
                        }
                        [ce setTexture:visbuf_hw_id_tex_ atIndex:0];
                        [ce setTexture:depth_tex_ atIndex:1];
                        [ce setTexture:hdr_color_tex_ atIndex:2];
                        [ce setTexture:normal_rough_tex_ atIndex:3];
                        [ce setTexture:visbuf_resolved_depth_tex_ atIndex:4];
                        [ce setTexture:shadow_depth_tex_ atIndex:5];
                        [ce dispatchThreads:MTLSizeMake(vp.width, vp.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        [ce endEncoding];
                    }

                    // 7. Wave 8 Track 3: Resolve merged HW+SW Depth back into depth_tex_ for GTAO/Fog/SparseGI/SSR!
                    bool did_depth_resolve = false;
                    if (visbuf_depth_resolve_enabled_ && !visbuf_sw_tasks_cpu.empty() &&
                        visbuf_depth_resolve_pso_ && depth_always_write_) {
                        MTLRenderPassDescriptor* dpd = [MTLRenderPassDescriptor renderPassDescriptor];
                        dpd.depthAttachment.texture = depth_tex_;
                        dpd.depthAttachment.loadAction = MTLLoadActionLoad;
                        dpd.depthAttachment.storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> denc = [cb renderCommandEncoderWithDescriptor:dpd];
                        [denc setRenderPipelineState:visbuf_depth_resolve_pso_];
                        [denc setDepthStencilState:depth_always_write_];
                        [denc setFragmentTexture:visbuf_resolved_depth_tex_ atIndex:0];
                        [denc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [denc endEncoding];
                        did_depth_resolve = true;
                    }

                    last_visbuf_stats_.visbuf_passes = 1u;
                    last_visbuf_stats_.meshlets_hw = static_cast<uint32_t>(visbuf_hw_tasks_cpu.size());
                    last_visbuf_stats_.meshlets_sw = static_cast<uint32_t>(visbuf_sw_tasks_cpu.size());
                    last_visbuf_stats_.sw_depth_resolved = did_depth_resolve ? 1u : 0u;
                }

                // 2B: Translucent Pass with Scene-Color & Depth Copy for Screen-Space Refraction
                if (has_translucent) {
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
                    trpd.depthAttachment.texture = depth_tex_;
                    trpd.depthAttachment.loadAction = MTLLoadActionLoad;
                    trpd.depthAttachment.storeAction = MTLStoreActionStore;

                    id<MTLRenderCommandEncoder> tenc = [cb renderCommandEncoderWithDescriptor:trpd];
                    encodeGeomSubpass(tenc, true,
                                      scene_color_copy_tex_ ? scene_color_copy_tex_ : white_tex_,
                                      scene_depth_copy_tex_ ? scene_depth_copy_tex_ : dummy_vsm_atlas_tex_);
                    [tenc endEncoding];
                }
            }
            markPass("HdrGeometryMRT", tp);

            // Pass 2d: Per-Object Motion Vectors (RG16F) + Semantic Actor Pick ID (R32Uint)
            tp = FPlatformTime::Seconds();
            if (object_vel_pick_pso_ && object_vel_tex_ && actor_id_tex_ && depth_tex_) {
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

                id<MTLRenderCommandEncoder> vpenc = [cb renderCommandEncoderWithDescriptor:vppd];
                [vpenc setRenderPipelineState:object_vel_pick_pso_];
                [vpenc setDepthStencilState:depth_readonly_];
                [vpenc setVertexBuffer:frame_cb_buf_ offset:0 atIndex:1];
                for (const auto& item : draws) {
                    if (item.shadow_only || item.translucent) continue;
                    if (!item.has_prev_model && item.actor_pick_id == 0u) continue;
                    CachedMeshBuffers* mb = ResolveMesh(item);
                    if (!mb || !mb->vbuf || !mb->ibuf) continue;
                    uint32_t icount = (item.index_count > 0 && item.first_index + item.index_count <= mb->icount)
                        ? item.index_count : mb->icount;
                    uint32_t fidx = (item.first_index + icount <= mb->icount) ? item.first_index : 0u;
                    ObjectVelPickUniformsCpu ovp{};
                    ovp.model = item.uniforms.model;
                    ovp.prev_model = item.has_prev_model ? item.prev_model : item.uniforms.model;
                    ovp.id_flags[0] = item.actor_pick_id;
                    const bool use_prev_skin = (mb->has_prev_pos && mb->prev_pos_buf != nil);
                    ovp.id_flags[1] = use_prev_skin ? 1u : 0u;
                    [vpenc setVertexBuffer:mb->vbuf offset:0 atIndex:0];
                    [vpenc setVertexBytes:&ovp length:sizeof(ovp) atIndex:2];
                    [vpenc setVertexBuffer:(use_prev_skin ? mb->prev_pos_buf : mb->vbuf) offset:0 atIndex:3];
                    [vpenc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                      indexCount:icount
                                       indexType:(mb->use_16bit_indices ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32)
                                     indexBuffer:mb->ibuf
                               indexBufferOffset:static_cast<NSUInteger>(fidx) * (mb->use_16bit_indices ? sizeof(uint16_t) : sizeof(uint32_t))];
                }
                [vpenc endEncoding];
            }
            markPass("ObjectVelocityAndPick", tp);

            // Pass 2c: VSM GPU Page Marking from Pass 2 Depth Buffer (for next frame's dirty page list)
            if (vsm_u.params[0] != 0u && vsm_mark_pso_ && vsm_page_req_buf_) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit fillBuffer:vsm_page_req_buf_ range:NSMakeRange(0, vsm_page_req_buf_.length) value:0];
                [blit endEncoding];

                id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
                [cenc setComputePipelineState:vsm_mark_pso_];
                [cenc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                [cenc setBytes:&vsm_u length:sizeof(vsm_u) atIndex:1];
                [cenc setBuffer:vsm_page_req_buf_ offset:0 atIndex:2];
                [cenc setTexture:depth_tex_ atIndex:0];
                [cenc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(render_w_), static_cast<NSUInteger>(render_h_), 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [cenc endEncoding];
            }

            // Pass 2a: Hi-Z Depth Pyramid Build + Two-Phase Hi-Z Disocclusion Rescue + GPU RVT Feedback!
            tp = FPlatformTime::Seconds();
            auto buildHiZPyramid = [&]() {
                if (!hiz_tex_ || !hiz_mip0_pso_ || !hiz_down_pso_ || hiz_mip_count_ < 1u) return;
                id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
                id<MTLTexture> mip0_view = [hiz_tex_ newTextureViewWithPixelFormat:MTLPixelFormatR32Float
                                                                       textureType:MTLTextureType2D
                                                                            levels:NSMakeRange(0, 1)
                                                                            slices:NSMakeRange(0, 1)];
                if (!mip0_view) {
                    [cenc endEncoding];
                    return;
                }
                [cenc setComputePipelineState:hiz_mip0_pso_];
                [cenc setTexture:depth_tex_ atIndex:0];
                [cenc setTexture:mip0_view atIndex:1];
                [cenc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(render_w_), static_cast<NSUInteger>(render_h_), 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [cenc setComputePipelineState:hiz_down_pso_];
                id<MTLTexture> prev_view = mip0_view;
                NSUInteger mw = static_cast<NSUInteger>(render_w_);
                NSUInteger mh = static_cast<NSUInteger>(render_h_);
                for (uint32_t mip = 1u; mip < hiz_mip_count_; ++mip) {
                    mw = std::max<NSUInteger>(1, mw >> 1);
                    mh = std::max<NSUInteger>(1, mh >> 1);
                    id<MTLTexture> dst_view = [hiz_tex_ newTextureViewWithPixelFormat:MTLPixelFormatR32Float
                                                                          textureType:MTLTextureType2D
                                                                               levels:NSMakeRange(mip, 1)
                                                                               slices:NSMakeRange(0, 1)];
                    if (!dst_view) break;
                    [cenc setTexture:prev_view atIndex:0];
                    [cenc setTexture:dst_view atIndex:1];
                    MTLSize tg = MTLSizeMake(std::min<NSUInteger>(16, mw), std::min<NSUInteger>(16, mh), 1);
                    [cenc dispatchThreads:MTLSizeMake(mw, mh, 1) threadsPerThreadgroup:tg];
                    prev_view = dst_view;
                }
                [cenc endEncoding];
                hiz_valid_ = true;
            };
            buildHiZPyramid();

            // Two-Phase Hi-Z Phase 2: re-test Phase-1 occluded draws against current-frame Hi-Z & render rescued draws!
            if (indirect_draw_count > 0u && !indirect_buckets.empty() &&
                indirect_cmd_buf_phase2_ && indirect_encode_arg_buf_phase2_ &&
                indirect_encode_pbr_phase2_pso_ && indirect_occluded_buf_ && indirect_occluded_cnt_buf_ &&
                phase2_cull_u.hiz_enabled != 0u && hiz_tex_) {
                phase2_cull_u.hiz_enabled = 1u;
                id<MTLComputeCommandEncoder> p2c = [cb computeCommandEncoder];
                [p2c setComputePipelineState:indirect_encode_pbr_phase2_pso_];
                [p2c setBuffer:indirect_records_buf_ offset:0 atIndex:0];
                [p2c setBuffer:indirect_mesh_refs_buf_ offset:0 atIndex:1];
                [p2c setBuffer:indirect_uniforms_buf_ offset:0 atIndex:2];
                [p2c setBytes:&phase2_cull_u length:sizeof(phase2_cull_u) atIndex:3];
                [p2c setBuffer:frame_cb_buf_ offset:0 atIndex:4];
                [p2c setBuffer:indirect_scene_args_buf_ offset:0 atIndex:5];
                [p2c setBuffer:indirect_counts_buf_ offset:0 atIndex:6];
                [p2c setBuffer:indirect_encode_arg_buf_phase2_ offset:0 atIndex:7];
                [p2c setBuffer:indirect_occluded_buf_ offset:0 atIndex:8];
                [p2c setBuffer:indirect_occluded_cnt_buf_ offset:0 atIndex:9];
                [p2c setTexture:hiz_tex_ atIndex:0];
                [p2c setSamplerState:clamp_nearest_sampler_ atIndex:0];
                [p2c useResource:indirect_cmd_buf_phase2_ usage:MTLResourceUsageWrite];
                NSUInteger tg = std::min<NSUInteger>(indirect_encode_pbr_phase2_pso_.maxTotalThreadsPerThreadgroup, 64);
                [p2c dispatchThreads:MTLSizeMake(indirect_draw_count, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                [p2c endEncoding];

                MTLRenderPassDescriptor* p2rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                p2rpd.colorAttachments[0].texture = hdr_color_tex_;
                p2rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                p2rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                p2rpd.colorAttachments[1].texture = normal_rough_tex_;
                p2rpd.colorAttachments[1].loadAction = MTLLoadActionLoad;
                p2rpd.colorAttachments[1].storeAction = MTLStoreActionStore;
                p2rpd.depthAttachment.texture = depth_tex_;
                p2rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                p2rpd.depthAttachment.storeAction = MTLStoreActionStore;

                id<MTLRenderCommandEncoder> p2enc = [cb renderCommandEncoderWithDescriptor:p2rpd];
                [p2enc setDepthStencilState:depth_opaque_];
                [p2enc useResource:frame_cb_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
                [p2enc useResource:indirect_uniforms_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
                [p2enc useResource:indirect_scene_args_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                [p2enc useResource:indirect_tex_arg_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                [p2enc useResource:indirect_tex_indices_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                if (indirect_custom_params_buf_) [p2enc useResource:indirect_custom_params_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                if (mpc_uniforms_buf_) [p2enc useResource:mpc_uniforms_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                if (clustered_lights_buf_) [p2enc useResource:clustered_lights_buf_ usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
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

                // Refresh Hi-Z with rescued geometry so next frame's Phase-1 Hi-Z is 100% up-to-date
                buildHiZPyramid();
            }

            // Pass 2a-RVT: GPU Tile-Feedback Pass (writes visible virtual tile requests for RVT streaming)
            rvt_feedback_dispatched_ = false;
            if (rvt_u_.dims_enabled[3] != 0u && rvt_feedback_pso_ && rvt_feedback_buf_ && depth_tex_) {
                id<MTLBlitCommandEncoder> rblit = [cb blitCommandEncoder];
                [rblit fillBuffer:rvt_feedback_buf_ range:NSMakeRange(0, 256u * sizeof(uint32_t)) value:0];
                [rblit endEncoding];
                id<MTLComputeCommandEncoder> renc = [cb computeCommandEncoder];
                [renc setComputePipelineState:rvt_feedback_pso_];
                [renc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                [renc setBytes:&rvt_u_ length:sizeof(rvt_u_) atIndex:1];
                [renc setBuffer:rvt_feedback_buf_ offset:0 atIndex:2];
                [renc setTexture:depth_tex_ atIndex:0];
                NSUInteger gx = static_cast<NSUInteger>((render_w_ + 7) / 8);
                NSUInteger gy = static_cast<NSUInteger>((render_h_ + 7) / 8);
                [renc dispatchThreads:MTLSizeMake(std::max<NSUInteger>(1, gx), std::max<NSUInteger>(1, gy), 1)
                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [renc endEncoding];
                rvt_feedback_dispatched_ = true;
            }
            markPass("HiZPyramid", tp);

            // Pass 2b: Deferred Decals
            tp = FPlatformTime::Seconds();
            if (!decals.empty() && decal_cube_buf_ && decal_pso_) {
                MTLRenderPassDescriptor* dpd = [MTLRenderPassDescriptor renderPassDescriptor];
                dpd.colorAttachments[0].texture = hdr_color_tex_;
                dpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                dpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> denc = [cb renderCommandEncoderWithDescriptor:dpd];
                [denc setRenderPipelineState:decal_pso_];
                [denc setVertexBuffer:decal_cube_buf_ offset:0 atIndex:0];
                [denc setVertexBuffer:frame_cb_buf_ offset:0 atIndex:1];
                [denc setFragmentBuffer:frame_cb_buf_ offset:0 atIndex:0];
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

            // Pass 3: Half-Res GTAO + Depth-Aware Bilateral Blur
            tp = FPlatformTime::Seconds();
            if (enable_gtao && gtao_tex_ && gtao_blur_tex_) {
                MTLRenderPassDescriptor* gpd = [MTLRenderPassDescriptor renderPassDescriptor];
                gpd.colorAttachments[0].texture = gtao_tex_;
                gpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                gpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> genc = [cb renderCommandEncoderWithDescriptor:gpd];
                [genc setRenderPipelineState:gtao_pso_];
                [genc setFragmentBuffer:frame_cb_buf_ offset:0 atIndex:0];
                [genc setFragmentTexture:depth_tex_ atIndex:0];
                [genc setFragmentTexture:normal_rough_tex_ atIndex:1];
                [genc setFragmentSamplerState:clamp_nearest_sampler_ atIndex:0];
                [genc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [genc endEncoding];

                MTLRenderPassDescriptor* bpd = [MTLRenderPassDescriptor renderPassDescriptor];
                bpd.colorAttachments[0].texture = gtao_blur_tex_;
                bpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                bpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> benc = [cb renderCommandEncoderWithDescriptor:bpd];
                [benc setRenderPipelineState:gtao_blur_pso_];
                [benc setFragmentTexture:gtao_tex_ atIndex:0];
                [benc setFragmentTexture:depth_tex_ atIndex:1];
                [benc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                [benc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [benc endEncoding];
            }
            markPass("GTAO_Bilateral", tp);

            // Pass 3b: Optional Live Metal 3 Hardware Ray Tracing + Multi-Bounce RTGI + ReSTIR GI + SVGF Temporal/À-Trous Denoiser
            tp = FPlatformTime::Seconds();
            const bool enable_rt = ((aaa_flags & 64u) != 0u) && (rt_tlas_ != nil) && (rt_trace_pso_ != nil) && (rt_out_tex_ != nil);
            const bool enable_rt_multibounce = ((aaa_flags & 512u) != 0u) && (rt_multi_bounce_pso_ != nil) &&
                                               (rt_restir_init_rad_ != nil) && (rt_restir_init_meta_ != nil);
            const bool enable_rt_restir = enable_rt_multibounce && ((aaa_flags & 8192u) != 0u) &&
                                          (rt_restir_temporal_pso_ != nil) && (rt_restir_spatial_pso_ != nil) &&
                                          rt_restir_rad_[0] && rt_restir_rad_[1] && rt_restir_meta_[0] && rt_restir_meta_[1] &&
                                          rt_prev_depth_tex_ && rt_prev_normal_tex_;
            const bool enable_rt_denoise = ((aaa_flags & 1024u) != 0u) &&
                                           (rt_svgf_temporal_pso_ != nil) && (rt_svgf_atrous_pso_ != nil) && (rt_copy_gbuf_pso_ != nil) &&
                                           rt_hist_tex_[0] && rt_hist_tex_[1] && rt_moments_tex_[0] && rt_moments_tex_[1] &&
                                           rt_denoise_tex_[0] && rt_denoise_tex_[1] && rt_prev_depth_tex_ && rt_prev_normal_tex_;
            id<MTLTexture> final_rt_tex = rt_out_tex_;
            if (enable_rt) {
                id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
                const MTLSize rtGrid = MTLSizeMake(rt_out_tex_.width, rt_out_tex_.height, 1);
                const MTLSize rtTg = MTLSizeMake(8, 8, 1);
                if (enable_rt_multibounce) {
                    if (!rt_instance_meta_buf_) {
                        GpuRtInstanceMeta fallback_meta{};
                        rt_instance_meta_buf_ = [device_ newBufferWithBytes:&fallback_meta
                                                                     length:sizeof(GpuRtInstanceMeta)
                                                                    options:MTLResourceStorageModeShared];
                    }
                    uint32_t rt_params[4] = {++rt_frame_counter_, rt_instance_meta_count_, 0u, 0u};
                    [cenc setComputePipelineState:rt_multi_bounce_pso_];
                    [cenc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                    [cenc setAccelerationStructure:rt_tlas_ atBufferIndex:1];
                    [cenc setBytes:rt_params length:sizeof(rt_params) atIndex:2];
                    [cenc setBuffer:rt_instance_meta_buf_ offset:0 atIndex:3];
                    [cenc setTexture:rt_restir_init_rad_ atIndex:4];
                    [cenc setTexture:rt_restir_init_meta_ atIndex:5];
                } else {
                    [cenc setComputePipelineState:rt_trace_pso_];
                    [cenc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                    [cenc setAccelerationStructure:rt_tlas_ atBufferIndex:1];
                }
                for (const auto& [bid, blas] : rt_blas_cache_) {
                    if (blas) [cenc useResource:blas usage:MTLResourceUsageRead];
                }
                [cenc setTexture:depth_tex_ atIndex:0];
                [cenc setTexture:normal_rough_tex_ atIndex:1];
                [cenc setTexture:hdr_color_tex_ atIndex:2];
                [cenc setTexture:rt_out_tex_ atIndex:3];
                [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                [cenc dispatchThreads:rtGrid threadsPerThreadgroup:rtTg];

                if (enable_rt_restir) {
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];
                    const uint32_t r_read = rt_restir_idx_;
                    const uint32_t r_write = 1u - r_read;
                    uint32_t r_tparams[4] = {(rt_restir_initialized_ && frame.jitter_params[2] > 0.01f) ? 0u : 1u,
                                             rt_frame_counter_, 0u, 0u};
                    [cenc setComputePipelineState:rt_restir_temporal_pso_];
                    [cenc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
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
                    [cenc dispatchThreads:rtGrid threadsPerThreadgroup:rtTg];
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                    // Spatial ReSTIR reservoir reuse (6 Vogel-disk bilateral neighbors -> firefly-free GI)
                    uint32_t r_sparams[4] = {rt_frame_counter_, 14u, 0u, 0u};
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
                    [cenc dispatchThreads:rtGrid threadsPerThreadgroup:rtTg];

                    rt_restir_idx_ = r_read;
                    rt_restir_initialized_ = true;
                    final_rt_tex = rt_denoise_tex_[1];
                }

                if (enable_rt_denoise) {
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];
                    const uint32_t read_idx = rt_svgf_hist_idx_;
                    const uint32_t write_idx = 1u - read_idx;
                    uint32_t svgf_params[4] = {(rt_svgf_initialized_ && frame.jitter_params[2] > 0.01f) ? 0u : 1u, 0u, 0u, 0u};

                    [cenc setComputePipelineState:rt_svgf_temporal_pso_];
                    [cenc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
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
                    [cenc dispatchThreads:rtGrid threadsPerThreadgroup:rtTg];
                    [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                    // 3-pass edge-stopping À-Trous spatial wavelet filter (step sizes 1, 2, 4)
                    const uint32_t step_sizes[3] = {1u, 2u, 4u};
                    id<MTLTexture> atrous_src[3] = {rt_hist_tex_[write_idx], rt_denoise_tex_[0], rt_denoise_tex_[1]};
                    id<MTLTexture> atrous_dst[3] = {rt_denoise_tex_[0],      rt_denoise_tex_[1], rt_denoise_tex_[0]};
                    [cenc setComputePipelineState:rt_svgf_atrous_pso_];
                    [cenc setTexture:rt_moments_tex_[write_idx] atIndex:1];
                    [cenc setTexture:depth_tex_ atIndex:2];
                    [cenc setTexture:normal_rough_tex_ atIndex:3];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                    for (int ap = 0; ap < 3; ++ap) {
                        uint32_t sinfo[4] = {step_sizes[ap], 0u, 0u, 0u};
                        [cenc setBytes:sinfo length:sizeof(sinfo) atIndex:0];
                        [cenc setTexture:atrous_src[ap] atIndex:0];
                        [cenc setTexture:atrous_dst[ap] atIndex:4];
                        [cenc dispatchThreads:rtGrid threadsPerThreadgroup:rtTg];
                        [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];
                    }

                    // Save current half-res depth & normal history for next frame's temporal reprojection
                    [cenc setComputePipelineState:rt_copy_gbuf_pso_];
                    [cenc setTexture:depth_tex_ atIndex:0];
                    [cenc setTexture:normal_rough_tex_ atIndex:1];
                    [cenc setTexture:rt_prev_depth_tex_ atIndex:2];
                    [cenc setTexture:rt_prev_normal_tex_ atIndex:3];
                    [cenc setSamplerState:clamp_nearest_sampler_ atIndex:0];
                    [cenc dispatchThreads:rtGrid threadsPerThreadgroup:rtTg];

                    final_rt_tex = rt_denoise_tex_[0];
                    rt_svgf_hist_idx_ = write_idx;
                    rt_svgf_initialized_ = true;
                }
                [cenc endEncoding];
            }
            markPass("HardwareRayTracing", tp);

            // Pass 3c: Optional 3D Froxel Volumetric Fog (Light Shafts / God Rays)
            tp = FPlatformTime::Seconds();
            const bool enable_froxel_fog = ((aaa_flags & 128u) != 0u) && froxel_inject_pso_ && froxel_integrate_pso_ &&
                                           froxel_scatter_tex_ && froxel_accum_tex_;
            if (enable_froxel_fog) {
                id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
                [cenc setComputePipelineState:froxel_inject_pso_];
                [cenc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                [cenc setTexture:shadow_depth_tex_ atIndex:0];
                [cenc setTexture:froxel_scatter_tex_ atIndex:1];
                [cenc dispatchThreads:MTLSizeMake(128, 72, 48) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
                [cenc memoryBarrierWithScope:MTLBarrierScopeTextures];

                [cenc setComputePipelineState:froxel_integrate_pso_];
                [cenc setTexture:froxel_scatter_tex_ atIndex:0];
                [cenc setTexture:froxel_accum_tex_ atIndex:1];
                [cenc dispatchThreads:MTLSizeMake(128, 72, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [cenc endEncoding];
            }
            markPass("VolumetricFogFroxels", tp);

            // Pass 4: VioGI Indirect Bounce + GPU SDF DFAO + Hardware RT + Froxel Fog + SSR + GTAO Composite -> hdr_lit_tex_
            tp = FPlatformTime::Seconds();
            {
                MTLRenderPassDescriptor* vpd = [MTLRenderPassDescriptor renderPassDescriptor];
                vpd.colorAttachments[0].texture = hdr_lit_tex_;
                vpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                vpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> venc = [cb renderCommandEncoderWithDescriptor:vpd];
                SdfGiUniformsGpu sdf_u{};
                sdf_u.bounds_min[0] = static_cast<float>(sdf_bounds_min_.X);
                sdf_u.bounds_min[1] = static_cast<float>(sdf_bounds_min_.Y);
                sdf_u.bounds_min[2] = static_cast<float>(sdf_bounds_min_.Z);
                sdf_u.bounds_min[3] = has_global_sdf_ ? 1.0f : 0.0f;
                sdf_u.bounds_max[0] = static_cast<float>(sdf_bounds_max_.X);
                sdf_u.bounds_max[1] = static_cast<float>(sdf_bounds_max_.Y);
                sdf_u.bounds_max[2] = static_cast<float>(sdf_bounds_max_.Z);
                sdf_u.bounds_max[3] = enable_rt ? 1.0f : 0.0f;
                [venc setRenderPipelineState:viogi_pso_];
                [venc setFragmentBuffer:frame_cb_buf_ offset:0 atIndex:0];
                [venc setFragmentBytes:&sdf_u length:sizeof(sdf_u) atIndex:1];
                [venc setFragmentTexture:hdr_color_tex_ atIndex:0];
                [venc setFragmentTexture:normal_rough_tex_ atIndex:1];
                [venc setFragmentTexture:depth_tex_ atIndex:2];
                [venc setFragmentTexture:(enable_gtao ? gtao_blur_tex_ : white_tex_) atIndex:3];
                [venc setFragmentTexture:(global_sdf_tex_ ? global_sdf_tex_ : dummy_sdf_tex_) atIndex:4];
                [venc setFragmentTexture:(enable_rt ? final_rt_tex : white_tex_) atIndex:5];
                [venc setFragmentTexture:(enable_froxel_fog ? froxel_accum_tex_ : dummy_froxel_tex_) atIndex:6];
                [venc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                [venc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [venc endEncoding];
            }
            markPass("VioGI_SSR_Composite", tp);

            // Pass 4-SparseGI: Wave 8 Track 2 O(1) Spatial-Hashed Sparse Brick SDF + Bilateral Denoised Radiance Cache
            if ((sparse_sdf_hdr_.brick_grid_dims[3] != 0u || sparse_sdf_hdr_.probe_params[3] > 0.5f) &&
                sparse_gi_gather_pso_ && sparse_gi_bilateral_pso_ &&
                sparse_brick_table_buf_ && sparse_brick_pool_buf_ &&
                sparse_probes_buf_ && sparse_probe_hash_buf_ &&
                sparse_gi_raw_tex_ && hdr_cloud_tmp_tex_) {
                tp = FPlatformTime::Seconds();
                {
                    id<MTLComputeCommandEncoder> sgi_enc = [cb computeCommandEncoder];
                    [sgi_enc setComputePipelineState:sparse_gi_gather_pso_];
                    [sgi_enc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                    [sgi_enc setBytes:&sparse_sdf_hdr_ length:sizeof(sparse_sdf_hdr_) atIndex:1];
                    [sgi_enc setBuffer:sparse_brick_table_buf_ offset:0 atIndex:2];
                    [sgi_enc setBuffer:sparse_brick_pool_buf_ offset:0 atIndex:3];
                    [sgi_enc setBuffer:sparse_probes_buf_ offset:0 atIndex:4];
                    [sgi_enc setBuffer:sparse_probe_hash_buf_ offset:0 atIndex:5];
                    [sgi_enc setTexture:normal_rough_tex_ atIndex:0];
                    [sgi_enc setTexture:depth_tex_ atIndex:1];
                    [sgi_enc setTexture:sparse_gi_raw_tex_ atIndex:2];
                    [sgi_enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(render_w_), static_cast<NSUInteger>(render_h_), 1)
                       threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [sgi_enc endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> benc = [cb computeCommandEncoder];
                    [benc setComputePipelineState:sparse_gi_bilateral_pso_];
                    [benc setTexture:hdr_lit_tex_ atIndex:0];
                    [benc setTexture:sparse_gi_raw_tex_ atIndex:1];
                    [benc setTexture:normal_rough_tex_ atIndex:2];
                    [benc setTexture:depth_tex_ atIndex:3];
                    [benc setTexture:hdr_cloud_tmp_tex_ atIndex:4];
                    [benc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(render_w_), static_cast<NSUInteger>(render_h_), 1)
                       threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [benc endEncoding];
                }
                id<MTLBlitCommandEncoder> sblit = [cb blitCommandEncoder];
                [sblit copyFromTexture:hdr_cloud_tmp_tex_ toTexture:hdr_lit_tex_];
                [sblit endEncoding];
                markPass("SparseSdfRadianceCacheGI", tp);
            }

            // Pass 4-Cloud: Optional 3D Perlin-Worley Volumetric Clouds + Terrain Cloud Shadows
            if (cloud_u_.altitude_coverage[3] > 0.5f && volumetric_clouds_3d_pso_ && cloud_noise_3d_tex_ && hdr_cloud_tmp_tex_) {
                tp = FPlatformTime::Seconds();
                if (!cloud_noise_3d_baked_ && cloud_noise_3d_pso_) {
                    id<MTLComputeCommandEncoder> cnenc = [cb computeCommandEncoder];
                    [cnenc setComputePipelineState:cloud_noise_3d_pso_];
                    [cnenc setTexture:cloud_noise_3d_tex_ atIndex:0];
                    [cnenc dispatchThreads:MTLSizeMake(64, 64, 64) threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
                    [cnenc endEncoding];
                    cloud_noise_3d_baked_ = true;
                }
                MTLRenderPassDescriptor* cpd = [MTLRenderPassDescriptor renderPassDescriptor];
                cpd.colorAttachments[0].texture = hdr_cloud_tmp_tex_;
                cpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                cpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> cenc = [cb renderCommandEncoderWithDescriptor:cpd];
                [cenc setRenderPipelineState:volumetric_clouds_3d_pso_];
                [cenc setFragmentBuffer:frame_cb_buf_ offset:0 atIndex:0];
                [cenc setFragmentBytes:&cloud_u_ length:sizeof(cloud_u_) atIndex:1];
                [cenc setFragmentTexture:hdr_lit_tex_ atIndex:0];
                [cenc setFragmentTexture:depth_tex_ atIndex:1];
                [cenc setFragmentTexture:cloud_noise_3d_tex_ atIndex:2];
                [cenc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                [cenc setFragmentSamplerState:linear_sampler_ atIndex:1];
                [cenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [cenc endEncoding];

                id<MTLBlitCommandEncoder> cblit = [cb blitCommandEncoder];
                [cblit copyFromTexture:hdr_cloud_tmp_tex_ toTexture:hdr_lit_tex_];
                [cblit endEncoding];
                markPass("VolumetricClouds3D", tp);
            }

            // Pass 4-Fluid: Optional 3D Eulerian Navier-Stokes Smoke & Fire Ray-March Composite
            if (fluid_u_.bounds_min[3] > 0.5f && fluid3d_raymarch_pso_ && fluid_vol_tex_) {
                tp = FPlatformTime::Seconds();
                MTLRenderPassDescriptor* fpd = [MTLRenderPassDescriptor renderPassDescriptor];
                fpd.colorAttachments[0].texture = hdr_lit_tex_;
                fpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                fpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> fenc = [cb renderCommandEncoderWithDescriptor:fpd];
                [fenc setRenderPipelineState:fluid3d_raymarch_pso_];
                [fenc setFragmentBuffer:frame_cb_buf_ offset:0 atIndex:0];
                [fenc setFragmentBytes:&fluid_u_ length:sizeof(fluid_u_) atIndex:1];
                [fenc setFragmentTexture:depth_tex_ atIndex:0];
                [fenc setFragmentTexture:fluid_vol_tex_ atIndex:1];
                [fenc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                [fenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [fenc endEncoding];
                markPass("Fluid3DRayMarch", tp);
            }

            // Pass 4a: Optional Native Apple MetalFX Hardware Temporal Super-Resolution
            id<MTLTexture> resolved_hdr_for_post = hdr_lit_tex_;
            tp = FPlatformTime::Seconds();
            bool used_metalfx = false;
            if (render_scale_ < 0.99f && metalfx_scaler_ && motion_vec_pso_ && motion_vec_tex_ && upscaled_hdr_tex_ &&
                object_vel_tex_ && actor_id_tex_) {
                if (@available(macOS 13.0, *)) {
                    id<MTLComputeCommandEncoder> menc = [cb computeCommandEncoder];
                    [menc setComputePipelineState:motion_vec_pso_];
                    [menc setBuffer:frame_cb_buf_ offset:0 atIndex:0];
                    [menc setTexture:depth_tex_ atIndex:0];
                    [menc setTexture:motion_vec_tex_ atIndex:1];
                    [menc setTexture:object_vel_tex_ atIndex:2];
                    [menc setTexture:actor_id_tex_ atIndex:3];
                    [menc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(render_w_), static_cast<NSUInteger>(render_h_), 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [menc endEncoding];

                    metalfx_scaler_.colorTexture = hdr_lit_tex_;
                    metalfx_scaler_.depthTexture = depth_tex_;
                    metalfx_scaler_.motionTexture = motion_vec_tex_;
                    metalfx_scaler_.outputTexture = upscaled_hdr_tex_;
                    metalfx_scaler_.jitterOffsetX = frame.jitter_params[0] * static_cast<float>(render_w_) * 0.5f;
                    metalfx_scaler_.jitterOffsetY = -frame.jitter_params[1] * static_cast<float>(render_h_) * 0.5f;
                    metalfx_scaler_.motionVectorScaleX = 1.0f;
                    metalfx_scaler_.motionVectorScaleY = 1.0f;
                    metalfx_scaler_.reset = (!taa_initialized_) ? YES : NO;
                    [metalfx_scaler_ encodeToCommandBuffer:cb];
                    resolved_hdr_for_post = upscaled_hdr_tex_;
                    used_metalfx = true;
                }
            }
            if (used_metalfx) markPass("MetalFX_Upscale", tp);

            // Pass 4b: GPU Luminance Histogram Auto-Exposure (Eye Adaptation)
            tp = FPlatformTime::Seconds();
            const bool enable_auto_exp = (aaa_flags & 32u) != 0u;
            if (enable_auto_exp && auto_exposure_hist_pso_ && auto_exposure_adapt_pso_ &&
                exposure_hist_buf_ && exposure_state_buf_) {
                id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
                [cenc setComputePipelineState:auto_exposure_hist_pso_];
                [cenc setTexture:hdr_lit_tex_ atIndex:0];
                [cenc setTexture:normal_rough_tex_ atIndex:1];
                [cenc setBuffer:exposure_hist_buf_ offset:0 atIndex:0];
                NSUInteger gx = static_cast<NSUInteger>((render_w_ + 1) / 2);
                NSUInteger gy = static_cast<NSUInteger>((render_h_ + 1) / 2);
                MTLSize tg = MTLSizeMake(16, 16, 1);
                MTLSize grid = MTLSizeMake((gx + 15) / 16, (gy + 15) / 16, 1);
                [cenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

                [cenc setComputePipelineState:auto_exposure_adapt_pso_];
                [cenc setBuffer:exposure_hist_buf_ offset:0 atIndex:0];
                [cenc setBuffer:exposure_state_buf_ offset:0 atIndex:1];
                [cenc setBuffer:frame_cb_buf_ offset:0 atIndex:2];
                [cenc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [cenc endEncoding];
            }
            markPass("AutoExposure", tp);

            // Pass 5: Multi-Pass Dual-Kawase HDR Bloom (Half -> Quarter -> Eighth -> Quarter -> Half)
            tp = FPlatformTime::Seconds();
            id<MTLTexture> bloomResultTex = white_tex_;
            if (enable_bloom && bloom_down_tex_[0] && bloom_up_tex_[0]) {
                auto encodeFs = [&](id<MTLTexture> dst, id<MTLRenderPipelineState> pso,
                                    id<MTLTexture> t0, id<MTLTexture> t1, bool bindFrame) {
                    MTLRenderPassDescriptor* pd = [MTLRenderPassDescriptor renderPassDescriptor];
                    pd.colorAttachments[0].texture = dst;
                    pd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                    pd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pd];
                    [e setRenderPipelineState:pso];
                    if (bindFrame) {
                        [e setFragmentBuffer:frame_cb_buf_ offset:0 atIndex:0];
                        [e setFragmentBuffer:exposure_state_buf_ offset:0 atIndex:1];
                    }
                    [e setFragmentTexture:t0 atIndex:0];
                    if (t1) [e setFragmentTexture:t1 atIndex:1];
                    [e setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [e endEncoding];
                };
                encodeFs(bloom_down_tex_[0], bloom_thresh_pso_, resolved_hdr_for_post, nil, true);
                encodeFs(bloom_down_tex_[1], bloom_down_pso_, bloom_down_tex_[0], nil, false);
                encodeFs(bloom_down_tex_[2], bloom_down_pso_, bloom_down_tex_[1], nil, false);
                encodeFs(bloom_up_tex_[1], bloom_up_pso_, bloom_down_tex_[2], bloom_down_tex_[1], false);
                encodeFs(bloom_up_tex_[0], bloom_up_pso_, bloom_up_tex_[1], bloom_down_tex_[0], false);
                bloomResultTex = bloom_up_tex_[0];
            }
            markPass("DualKawaseBloom", tp);

            // Pass 6: VioTAA + Bloom + Exposure + ACES Filmic Tonemap + Vignette + Gamma -> colorTarget + taa_hist_write
            tp = FPlatformTime::Seconds();
            {
                const uint32_t read_idx = taa_hist_idx_;
                const uint32_t write_idx = 1u - read_idx;
                MTLRenderPassDescriptor* tpd = [MTLRenderPassDescriptor renderPassDescriptor];
                tpd.colorAttachments[0].texture = colorTarget;
                tpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                tpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                tpd.colorAttachments[1].texture = taa_hist_tex_[write_idx];
                tpd.colorAttachments[1].loadAction = MTLLoadActionDontCare;
                tpd.colorAttachments[1].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> tenc = [cb renderCommandEncoderWithDescriptor:tpd];
                [tenc setRenderPipelineState:taa_tonemap_pso_];
                if (used_metalfx) {
                    GpuFrameConstants mfx_frame = frame;
                    mfx_frame.jitter_params[2] = 0.0f;
                    [tenc setFragmentBytes:&mfx_frame length:sizeof(mfx_frame) atIndex:0];
                } else {
                    [tenc setFragmentBuffer:frame_cb_buf_ offset:0 atIndex:0];
                }
                [tenc setFragmentBuffer:exposure_state_buf_ offset:0 atIndex:1];
                [tenc setFragmentTexture:resolved_hdr_for_post atIndex:0];
                [tenc setFragmentTexture:taa_hist_tex_[read_idx] atIndex:1];
                [tenc setFragmentTexture:depth_tex_ atIndex:2];
                [tenc setFragmentTexture:bloomResultTex atIndex:3];
                [tenc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                [tenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [tenc endEncoding];
                taa_hist_idx_ = write_idx;
                taa_initialized_ = true;
            }
            markPass("VioTAA_ACES_Tonemap", tp);

            // Pass 7: Crisp Post-TAA 2D HUD & VioUI Canvas
            tp = FPlatformTime::Seconds();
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
                if (!hud_ring_buf_ || hud_ring_buf_.length < hbytes) {
                    hud_ring_buf_ = [device_ newBufferWithLength:std::max<size_t>(hbytes, 65536u)
                                                         options:MTLResourceStorageModeShared];
                }
                std::memcpy([hud_ring_buf_ contents], hud_scratch_.data(), hbytes);

                MTLRenderPassDescriptor* hpd = [MTLRenderPassDescriptor renderPassDescriptor];
                hpd.colorAttachments[0].texture = colorTarget;
                hpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                hpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> henc = [cb renderCommandEncoderWithDescriptor:hpd];
                [henc setRenderPipelineState:hud_pso_];
                [henc setVertexBuffer:hud_ring_buf_ offset:0 atIndex:0];
                [henc setFragmentTexture:font_tex_ atIndex:0];
                [henc setFragmentSamplerState:clamp_linear_sampler_ atIndex:0];
                // Batch consecutive HUD quads sharing the same UI image texture (1 draw when all solid/text)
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
                    [henc setFragmentTexture:img_tex atIndex:1];
                    [henc drawPrimitives:MTLPrimitiveTypeTriangle
                             vertexStart:qstart * 6u
                             vertexCount:(qend - qstart) * 6u];
                    qstart = qend;
                }
                [henc endEncoding];
            }
            markPass("HudOverlay", tp);

            if (drawable && colorTarget != offscreen_color_ && offscreen_color_) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromTexture:colorTarget
                          sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(static_cast<NSUInteger>(width_), static_cast<NSUInteger>(height_), 1)
                            toTexture:offscreen_color_
                     destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                [blit endEncoding];
                [cb presentDrawable:drawable];
            }

            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError && cb.error) {
                std::fprintf(stderr, "LogOoovioMetal: Error: Metal command buffer error: %s\n",
                             cb.error.localizedDescription ? cb.error.localizedDescription.UTF8String : "unknown");
            }
            if (last_gpu_driven_stats_.indirect_submitted > 0u && indirect_counts_buf_) {
                uint32_t counts[4] = {0u, 0u, 0u, 0u};
                std::memcpy(counts, [indirect_counts_buf_ contents], sizeof(counts));
                last_gpu_driven_stats_.indirect_visible = counts[0] + counts[2];
                last_gpu_driven_stats_.indirect_culled = (counts[1] >= counts[2]) ? (counts[1] - counts[2]) : 0u;
                last_gpu_driven_stats_.two_phase_rescued = counts[2];
                last_gpu_driven_stats_.two_phase_retested = counts[3];
            }
            if (last_visbuf_stats_.visbuf_passes > 0u && visbuf_stats_buf_) {
                uint32_t vsc[4] = {0u, 0u, 0u, 0u};
                std::memcpy(vsc, [visbuf_stats_buf_ contents], sizeof(vsc));
                last_visbuf_stats_.sw_tris_rasterized = vsc[0];
                last_visbuf_stats_.visbuf_pixels_shaded = vsc[1];
                last_visbuf_stats_.tiles_classified = vsc[2];
                last_visbuf_stats_.material_buckets_active = static_cast<uint32_t>(__builtin_popcount(vsc[3]));
            }
            // Record real Metal hardware GPU execution time for this command buffer
            if (@available(macOS 10.15, *)) {
                double g0 = [cb GPUStartTime];
                double g1 = [cb GPUEndTime];
                if (g1 > g0) {
                    last_frame_gpu_ms_ = (g1 - g0) * 1000.0;
                    double cpu_total = 0.0;
                    for (const auto& pt : last_pass_timings_) cpu_total += pt.cpu_ms;
                    if (cpu_total > 1e-6) {
                        for (auto& pt : last_pass_timings_) {
                            pt.gpu_ms = last_frame_gpu_ms_ * (pt.cpu_ms / cpu_total);
                        }
                    }
                }
            }
            return true;
        }
    }

    bool UploadFluidVolume3D(int nx, int ny, int nz, const float* rgba32f,
                             const GpuFluidVolumeUniforms& uniforms) override {
        if (!initialized_ || !device_ || !rgba32f || nx <= 0 || ny <= 0 || nz <= 0) return false;
        @autoreleasepool {
            fluid_u_ = uniforms;
            if (!fluid_vol_tex_ ||
                static_cast<int>(fluid_vol_tex_.width) != nx ||
                static_cast<int>(fluid_vol_tex_.height) != ny ||
                static_cast<int>(fluid_vol_tex_.depth) != nz) {
                MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
                td.textureType = MTLTextureType3D;
                td.pixelFormat = MTLPixelFormatRGBA32Float;
                td.width = static_cast<NSUInteger>(nx);
                td.height = static_cast<NSUInteger>(ny);
                td.depth = static_cast<NSUInteger>(nz);
                td.mipmapLevelCount = 1;
                td.usage = MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModeShared;
                fluid_vol_tex_ = [device_ newTextureWithDescriptor:td];
            }
            if (!fluid_vol_tex_) return false;
            const NSUInteger bpr = static_cast<NSUInteger>(nx) * 4u * sizeof(float);
            const NSUInteger bpi = bpr * static_cast<NSUInteger>(ny);
            [fluid_vol_tex_ replaceRegion:MTLRegionMake3D(0, 0, 0, static_cast<NSUInteger>(nx),
                                                          static_cast<NSUInteger>(ny), static_cast<NSUInteger>(nz))
                              mipmapLevel:0
                                    slice:0
                                withBytes:rgba32f
                              bytesPerRow:bpr
                            bytesPerImage:bpi];
            return true;
        }
    }

    bool ConfigureVolumetricClouds(const GpuCloudUniforms& uniforms) override {
        cloud_u_ = uniforms;
        return true;
    }

    bool StepOceanWaveComputeGpu(const GpuOceanComputeParams& params,
                                 std::vector<float>& out_height_foam_rgba) override {
        if (!initialized_ || !device_ || !queue_ || !ocean_wave_compute_pso_ || params.grid_size == 0u) return false;
        @autoreleasepool {
            const uint32_t N = params.grid_size;
            const size_t total_floats = static_cast<size_t>(N) * static_cast<size_t>(N) * 4u;
            id<MTLBuffer> out_buf = [device_ newBufferWithLength:total_floats * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
            if (!out_buf) return false;
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:ocean_wave_compute_pso_];
            [ce setBytes:&params length:sizeof(params) atIndex:0];
            [ce setBuffer:out_buf offset:0 atIndex:1];
            [ce dispatchThreads:MTLSizeMake(N, N, 1)
          threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(16, N), std::min<NSUInteger>(16, N), 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            out_height_foam_rgba.resize(total_floats);
            std::memcpy(out_height_foam_rgba.data(), out_buf.contents, total_floats * sizeof(float));
            return true;
        }
    }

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
            if (need_alloc) {
                fluid_vel_tex_[0] = makeTex3D(MTLPixelFormatRGBA16Float);
                fluid_vel_tex_[1] = makeTex3D(MTLPixelFormatRGBA16Float);
                fluid_scalar_tex_[0] = makeTex3D(MTLPixelFormatRGBA16Float);
                fluid_scalar_tex_[1] = makeTex3D(MTLPixelFormatRGBA16Float);
                fluid_curl_tex_ = makeTex3D(MTLPixelFormatRGBA16Float);
                fluid_div_tex_ = makeTex3D(MTLPixelFormatR32Float);
                fluid_press_tex_[0] = makeTex3D(MTLPixelFormatR32Float);
                fluid_press_tex_[1] = makeTex3D(MTLPixelFormatR32Float);
                if (!fluid_vel_tex_[0] || !fluid_scalar_tex_[0] || !fluid_press_tex_[0]) return false;
                // Zero-initialize private 3D textures via a single shared staging buffer blit
                const size_t zero_bytes = static_cast<size_t>(nx) * ny * nz * 8u;
                id<MTLBuffer> zbuf = [device_ newBufferWithLength:zero_bytes options:MTLResourceStorageModeShared];
                if (zbuf) {
                    std::memset(zbuf.contents, 0, zero_bytes);
                    id<MTLCommandBuffer> zcb = [queue_ commandBuffer];
                    id<MTLBlitCommandEncoder> be = [zcb blitCommandEncoder];
                    id<MTLTexture> init_list[4] = {fluid_vel_tex_[0], fluid_vel_tex_[1], fluid_scalar_tex_[0], fluid_scalar_tex_[1]};
                    for (int ti = 0; ti < 4; ++ti) {
                        [be copyFromBuffer:zbuf sourceOffset:0
                         sourceBytesPerRow:static_cast<NSUInteger>(nx) * 8u
                       sourceBytesPerImage:static_cast<NSUInteger>(nx) * ny * 8u
                                sourceSize:MTLSizeMake(nx, ny, nz)
                                 toTexture:init_list[ti] destinationSlice:0 destinationLevel:0
                         destinationOrigin:MTLOriginMake(0, 0, 0)];
                    }
                    [be endEncoding];
                    [zcb commit];
                    [zcb waitUntilCompleted];
                }
            }

            GpuFluidStepParams fp = step;
            fp.dims[0] = nx; fp.dims[1] = ny; fp.dims[2] = nz; fp.dims[3] = jiters;
            MTLSize grid = MTLSizeMake(nx, ny, nz);
            MTLSize tg = MTLSizeMake(std::min<uint32_t>(4u, nx), std::min<uint32_t>(4u, ny), std::min<uint32_t>(4u, nz));

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            // 1. Inject + Buoyancy + Curl (vel[0], scalar[0] -> vel[1], scalar[1], curl)
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:fluid3d_inject_pso_];
                [ce setBytes:&fp length:sizeof(fp) atIndex:0];
                [ce setTexture:fluid_vel_tex_[0] atIndex:0];
                [ce setTexture:fluid_scalar_tex_[0] atIndex:1];
                [ce setTexture:fluid_vel_tex_[1] atIndex:2];
                [ce setTexture:fluid_scalar_tex_[1] atIndex:3];
                [ce setTexture:fluid_curl_tex_ atIndex:4];
                [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                [ce endEncoding];
            }
            // 2. Vorticity Confinement + Semi-Lagrangian Advection (vel[1], scalar[1] -> vel[0], scalar[0])
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:fluid3d_advect_pso_];
                [ce setBytes:&fp length:sizeof(fp) atIndex:0];
                [ce setTexture:fluid_vel_tex_[1] atIndex:0];
                [ce setTexture:fluid_scalar_tex_[1] atIndex:1];
                [ce setTexture:fluid_curl_tex_ atIndex:2];
                [ce setTexture:fluid_vel_tex_[0] atIndex:3];
                [ce setTexture:fluid_scalar_tex_[0] atIndex:4];
                [ce setSamplerState:clamp_linear_sampler_ atIndex:0];
                [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                [ce endEncoding];
            }
            // 3. Divergence + Zero Pressure Init (vel[0] -> div, press[0])
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:fluid3d_div_pso_];
                [ce setBytes:&fp length:sizeof(fp) atIndex:0];
                [ce setTexture:fluid_vel_tex_[0] atIndex:0];
                [ce setTexture:fluid_div_tex_ atIndex:1];
                [ce setTexture:fluid_press_tex_[0] atIndex:2];
                [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                [ce endEncoding];
            }
            // 4. Jacobi Pressure Poisson Solver (jiters ping-pong passes)
            uint32_t p_src = 0u;
            for (uint32_t it = 0u; it < jiters; ++it) {
                uint32_t p_dst = 1u - p_src;
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:fluid3d_jacobi_pso_];
                [ce setBytes:&fp length:sizeof(fp) atIndex:0];
                [ce setTexture:fluid_press_tex_[p_src] atIndex:0];
                [ce setTexture:fluid_div_tex_ atIndex:1];
                [ce setTexture:fluid_press_tex_[p_dst] atIndex:2];
                [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                [ce endEncoding];
                p_src = p_dst;
            }
            // 5. Pressure Projection (vel[0], press[p_src] -> vel[1], then swap vel[0] <-> vel[1])
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:fluid3d_project_pso_];
                [ce setBytes:&fp length:sizeof(fp) atIndex:0];
                [ce setTexture:fluid_vel_tex_[0] atIndex:0];
                [ce setTexture:fluid_press_tex_[p_src] atIndex:1];
                [ce setTexture:fluid_vel_tex_[1] atIndex:2];
                [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                [ce endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            std::swap(fluid_vel_tex_[0], fluid_vel_tex_[1]);
            // Bind GPU-resident 3D density/temperature volume directly to raymarcher (ZERO CPU readback!)
            fluid_vol_tex_ = fluid_scalar_tex_[0];
            return true;
        }
    }

    bool StepOceanFftGpu(const GpuOceanFftParams& params,
                         std::vector<float>& out_height_foam_rgba) override {
        if (!initialized_ || !device_ || !queue_ ||
            !ocean_fft_spec_pso_ || !ocean_fft_pass_pso_ || !ocean_fft_final_pso_) return false;
        uint32_t N = params.grid_size;
        if (N < 8u || (N & (N - 1u)) != 0u || N > 256u) return false;
        uint32_t stages = 0u;
        for (uint32_t tmp = N; tmp > 1u; tmp >>= 1u) ++stages;
        @autoreleasepool {
            const size_t cplx_bytes = static_cast<size_t>(N) * N * 2u * sizeof(float);
            const size_t out_floats = static_cast<size_t>(N) * N * 4u;
            id<MTLBuffer> h_buf[2]  = {[device_ newBufferWithLength:cplx_bytes options:MTLResourceStorageModePrivate],
                                       [device_ newBufferWithLength:cplx_bytes options:MTLResourceStorageModePrivate]};
            id<MTLBuffer> dx_buf[2] = {[device_ newBufferWithLength:cplx_bytes options:MTLResourceStorageModePrivate],
                                       [device_ newBufferWithLength:cplx_bytes options:MTLResourceStorageModePrivate]};
            id<MTLBuffer> dy_buf[2] = {[device_ newBufferWithLength:cplx_bytes options:MTLResourceStorageModePrivate],
                                       [device_ newBufferWithLength:cplx_bytes options:MTLResourceStorageModePrivate]};
            id<MTLBuffer> out_buf   = [device_ newBufferWithLength:out_floats * sizeof(float) options:MTLResourceStorageModeShared];
            if (!h_buf[0] || !h_buf[1] || !dx_buf[0] || !dy_buf[0] || !out_buf) return false;

            MTLSize grid = MTLSizeMake(N, N, 1);
            MTLSize tg = MTLSizeMake(std::min<NSUInteger>(16, N), std::min<NSUInteger>(16, N), 1);
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];

            // 1. Phillips spectrum synthesis -> ping-pong slot 0
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:ocean_fft_spec_pso_];
                [ce setBytes:&params length:sizeof(params) atIndex:0];
                [ce setBuffer:h_buf[0] offset:0 atIndex:1];
                [ce setBuffer:dx_buf[0] offset:0 atIndex:2];
                [ce setBuffer:dy_buf[0] offset:0 atIndex:3];
                [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                [ce endEncoding];
            }

            // 2. Stockham 2D Inverse Radix-2 FFT: log2(N) horizontal + log2(N) vertical passes
            struct FftPassPush { uint32_t grid_size; uint32_t stage; uint32_t horizontal; uint32_t pad; };
            uint32_t cur = 0u;
            for (uint32_t dir = 0u; dir < 2u; ++dir) {
                const uint32_t horiz = (dir == 0u) ? 1u : 0u;
                for (uint32_t st = 0u; st < stages; ++st) {
                    const uint32_t nxt = 1u - cur;
                    FftPassPush pp{N, st, horiz, 0u};
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:ocean_fft_pass_pso_];
                    [ce setBytes:&pp length:sizeof(pp) atIndex:0];
                    [ce setBuffer:h_buf[cur] offset:0 atIndex:1];
                    [ce setBuffer:dx_buf[cur] offset:0 atIndex:2];
                    [ce setBuffer:dy_buf[cur] offset:0 atIndex:3];
                    [ce setBuffer:h_buf[nxt] offset:0 atIndex:4];
                    [ce setBuffer:dx_buf[nxt] offset:0 atIndex:5];
                    [ce setBuffer:dy_buf[nxt] offset:0 atIndex:6];
                    [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                    [ce endEncoding];
                    cur = nxt;
                }
            }

            // 3. Finalize checkerboard sign + choppiness + Jacobian whitecap foam
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:ocean_fft_final_pso_];
                [ce setBytes:&params length:sizeof(params) atIndex:0];
                [ce setBuffer:h_buf[cur] offset:0 atIndex:1];
                [ce setBuffer:dx_buf[cur] offset:0 atIndex:2];
                [ce setBuffer:dy_buf[cur] offset:0 atIndex:3];
                [ce setBuffer:out_buf offset:0 atIndex:4];
                [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                [ce endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            out_height_foam_rgba.resize(out_floats);
            std::memcpy(out_height_foam_rgba.data(), out_buf.contents, out_floats * sizeof(float));
            return true;
        }
    }

    bool ReadbackVelocityBufferRG16F(std::vector<float>& out_rg, int& out_w, int& out_h) override {
        if (!initialized_ || !object_vel_tex_) return false;
        @autoreleasepool {
            out_w = static_cast<int>(object_vel_tex_.width);
            out_h = static_cast<int>(object_vel_tex_.height);
            const size_t npix = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
            std::vector<uint16_t> raw(npix * 2u);
            [object_vel_tex_ getBytes:raw.data()
                          bytesPerRow:static_cast<NSUInteger>(out_w) * 4u
                           fromRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(out_w), static_cast<NSUInteger>(out_h))
                          mipmapLevel:0];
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
            for (size_t i = 0; i < npix * 2u; ++i) out_rg[i] = halfToFloat(raw[i]);
            return true;
        }
    }

    bool ReadbackActorPickIds(std::vector<uint32_t>& out_ids, int& out_w, int& out_h) override {
        if (!initialized_ || !actor_id_tex_) return false;
        @autoreleasepool {
            out_w = static_cast<int>(actor_id_tex_.width);
            out_h = static_cast<int>(actor_id_tex_.height);
            out_ids.resize(static_cast<size_t>(out_w) * static_cast<size_t>(out_h));
            [actor_id_tex_ getBytes:out_ids.data()
                        bytesPerRow:static_cast<NSUInteger>(out_w) * sizeof(uint32_t)
                         fromRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(out_w), static_cast<NSUInteger>(out_h))
                        mipmapLevel:0];
            return true;
        }
    }

    // Wave 7 Track 2: GPU-Resident Sparse 3D Brick SDF & World-Space Radiance Cache
    bool UploadSparseSdfAndRadianceCache(const FVioSparseSdfBrickGrid& sdf,
                                         const FVioRadianceCache& cache) override {
        if (!initialized_ || !device_) return false;
        @autoreleasepool {
            GpuSparseSdfHeader hdr{};
            const auto& bricks = sdf.Bricks();
            std::vector<uint32_t> brick_table(1u, 0xFFFFFFFFu);
            std::vector<float> brick_pool(512u, 1000.0f);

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
                brick_pool.resize(bricks.size() * 512u);
                for (size_t i = 0; i < bricks.size(); ++i) {
                    const auto& b = bricks[i];
                    const size_t flat = (static_cast<size_t>(b.bz - min_bz) * nyb + static_cast<size_t>(b.by - min_by)) * nxb
                                      + static_cast<size_t>(b.bx - min_bx);
                    if (flat < tcnt) brick_table[flat] = static_cast<uint32_t>(i);
                    std::memcpy(&brick_pool[i * 512u], b.sdf, 512u * sizeof(float));
                }
                const float vsz = std::max(sdf.VoxelSizeCm(), 1.0f);
                hdr.grid_min_voxel[0] = static_cast<float>(min_bx) * 8.0f * vsz;
                hdr.grid_min_voxel[1] = static_cast<float>(min_by) * 8.0f * vsz;
                hdr.grid_min_voxel[2] = static_cast<float>(min_bz) * 8.0f * vsz;
                hdr.grid_min_voxel[3] = vsz;
                hdr.brick_min_cnt[0] = min_bx;
                hdr.brick_min_cnt[1] = min_by;
                hdr.brick_min_cnt[2] = min_bz;
                hdr.brick_min_cnt[3] = static_cast<int32_t>(bricks.size());
                hdr.brick_grid_dims[0] = nxb;
                hdr.brick_grid_dims[1] = nyb;
                hdr.brick_grid_dims[2] = nzb;
                hdr.brick_grid_dims[3] = 1u;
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
            // Build O(1) 2048-bucket GPU spatial hash table sorted by 3D probe cell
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
            sparse_brick_pool_buf_  = MakeGpuBuffer(brick_pool.data(), brick_pool.size() * sizeof(float));
            sparse_probes_buf_      = MakeGpuBuffer(sorted_probes.data(), sorted_probes.size() * sizeof(GpuRadianceProbe));
            sparse_probe_hash_buf_  = MakeGpuBuffer(hash_cells.data(), hash_cells.size() * sizeof(GpuProbeHashCell));
            sparse_sdf_hdr_ = hdr;
            return sparse_brick_table_buf_ != nil && sparse_brick_pool_buf_ != nil &&
                   sparse_probes_buf_ != nil && sparse_probe_hash_buf_ != nil;
        }
    }

    // Wave 7/8 Track 3: Visibility Buffer Controls & Stats
    bool SupportsVisibilityBuffer() const override {
        return initialized_ && visbuf_clear_pso_ != nil && visbuf_sw_raster_pso_ != nil &&
               visbuf_shade_pso_ != nil && visbuf_hw_pso_ != nil;
    }
    void SetVisibilityBufferEnabled(bool enabled) override { visbuf_enabled_ = enabled; }
    bool IsVisibilityBufferEnabled() const override { return visbuf_enabled_; }
    void SetVisBufTileClassificationEnabled(bool enabled) override { visbuf_tile_classify_enabled_ = enabled; }
    bool IsVisBufTileClassificationEnabled() const override { return visbuf_tile_classify_enabled_; }
    void SetVisBufDepthResolveEnabled(bool enabled) override { visbuf_depth_resolve_enabled_ = enabled; }
    bool IsVisBufDepthResolveEnabled() const override { return visbuf_depth_resolve_enabled_; }
    GpuVisBufStats LastVisBufStats() const override { return last_visbuf_stats_; }

    bool SupportsGpuClothAndHair() const override {
        return initialized_ && cloth_predict_pso_ != nil && cloth_solve_pso_ != nil &&
               cloth_apply_pso_ != nil && groom_hair_sim_pso_ != nil;
    }

    // Wave 7 Track 5: GPU Compute XPBD Cloth & Groom Hair Solver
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
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:cloth_predict_pso_];
                [ce setBytes:&cp length:sizeof(cp) atIndex:0];
                [ce setBuffer:cloth_particles_buf_ offset:0 atIndex:1];
                [ce setBuffer:cloth_corr_buf_ offset:0 atIndex:2];
                [ce dispatchThreads:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, np), 1, 1)];
                [ce endEncoding];
            }
            for (uint32_t it = 0u; it < iters; ++it) {
                if (nc > 0u) {
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:cloth_solve_pso_];
                    [ce setBytes:&cp length:sizeof(cp) atIndex:0];
                    [ce setBuffer:cloth_particles_buf_ offset:0 atIndex:1];
                    [ce setBuffer:cloth_constraints_buf_ offset:0 atIndex:2];
                    [ce setBuffer:cloth_corr_buf_ offset:0 atIndex:3];
                    [ce dispatchThreads:MTLSizeMake(nc, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, nc), 1, 1)];
                    [ce endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:cloth_apply_pso_];
                    [ce setBytes:&cp length:sizeof(cp) atIndex:0];
                    [ce setBuffer:cloth_particles_buf_ offset:0 atIndex:1];
                    [ce setBuffer:cloth_corr_buf_ offset:0 atIndex:2];
                    [ce dispatchThreads:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, np), 1, 1)];
                    [ce endEncoding];
                }
            }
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

    // Wave 7 Track 8: 2x2 Diagnostic G-Buffer Contact Sheet
    bool ReadbackGBufferContactSheetRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) override {
        if (!initialized_ || !device_ || !queue_ || !gbuffer_contact_sheet_pso_ ||
            !offscreen_color_ || !normal_rough_tex_ || !depth_tex_ || !object_vel_tex_) {
            return false;
        }
        @autoreleasepool {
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
            [ce setTexture:object_vel_tex_ atIndex:3];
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

    bool ReadbackColorRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) override {
        if (!initialized_ || !offscreen_color_) return false;
        @autoreleasepool {
            out_w = width_;
            out_h = height_;
            size_t row_bytes = static_cast<size_t>(width_) * 4u;
            std::vector<uint8_t> bgra(row_bytes * static_cast<size_t>(height_));
            [offscreen_color_ getBytes:bgra.data()
                           bytesPerRow:row_bytes
                            fromRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(width_), static_cast<NSUInteger>(height_))
                           mipmapLevel:0];
            out_rgba8.resize(bgra.size());
            size_t npix = static_cast<size_t>(width_) * static_cast<size_t>(height_);
            for (size_t i = 0; i < npix; ++i) {
                out_rgba8[i * 4 + 0] = bgra[i * 4 + 2];
                out_rgba8[i * 4 + 1] = bgra[i * 4 + 1];
                out_rgba8[i * 4 + 2] = bgra[i * 4 + 0];
                out_rgba8[i * 4 + 3] = bgra[i * 4 + 3];
            }
            return true;
        }
    }

    bool SaveLastFramePNG(const std::string& file_path) override {
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        if (!ReadbackColorRGBA8(rgba, w, h)) return false;
        @autoreleasepool {
            std::error_code ec;
            fs::path p(file_path);
            if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);

            CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
            CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
            CGImageRef img = CGImageCreate(static_cast<size_t>(w), static_cast<size_t>(h), 8, 32,
                                           static_cast<size_t>(w) * 4, cs,
                                           static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) | static_cast<CGBitmapInfo>(kCGImageAlphaLast),
                                           prov, nullptr, false, kCGRenderingIntentDefault);
            CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:[NSString stringWithUTF8String:file_path.c_str()]];
            CGImageDestinationRef dest = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
            bool ok = false;
            if (dest && img) {
                CGImageDestinationAddImage(dest, img, nullptr);
                ok = CGImageDestinationFinalize(dest);
            }
            if (dest) CFRelease(dest);
            if (img) CGImageRelease(img);
            if (prov) CGDataProviderRelease(prov);
            if (cs) CGColorSpaceRelease(cs);
            return ok;
        }
    }

private:
    bool BuildCoreShaderPipelines() {
        std::string src = LoadMetalShaderSource();
        if (src.empty()) {
            Telemetry::Get().EmitLog("LogOoovioMetal", LogSeverity::Error, "Could not load ooovio_metal.metal shader source");
            return false;
        }
        NSError* err = nil;
        library_ = CompileMslToMetalLibrary(device_, src, true, &err);
        if (!library_) {
            std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "unknown shader error";
            Telemetry::Get().EmitLog("LogOoovioMetal", LogSeverity::Error, "Metal shader compile failed: " + msg);
            return false;
        }

        auto makeComputePSO = [&](NSString* fnName) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [library_ newFunctionWithName:fnName];
            if (!fn) return nil;
            MTLComputePipelineDescriptor* cd = [[MTLComputePipelineDescriptor alloc] init];
            cd.computeFunction = fn;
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
                Telemetry::Get().EmitLog("LogOoovioMetal", LogSeverity::Warning,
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
                Telemetry::Get().EmitLog("LogOoovioMetal", LogSeverity::Warning,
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

        skin_pso_ = makeComputePSO(@"skin_and_morph_kernel");
        if (!skin_pso_) return false;
        meshlet_cull_pso_ = makeComputePSO(@"meshlet_cull_kernel");
        meshlet_cull_compact_pso_ = makeComputePSO(@"meshlet_cull_compact_kernel");
        auto_exposure_hist_pso_ = makeComputePSO(@"auto_exposure_histogram_kernel");
        auto_exposure_adapt_pso_ = makeComputePSO(@"auto_exposure_adapt_kernel");
        sdf_gi_probe_pso_ = makeComputePSO(@"sdf_gi_probe_trace_kernel");
        hiz_mip0_pso_ = makeComputePSO(@"hiz_build_mip0_kernel");
        hiz_down_pso_ = makeComputePSO(@"hiz_downsample_kernel");
        clustered_light_cull_pso_ = makeComputePSO(@"clustered_light_cull_kernel");
        indirect_cull_pso_ = makeComputePSO(@"indirect_draw_cull_kernel");
        indirect_encode_pbr_pso_ = makeComputePSO(@"indirect_encode_pbr_kernel");
        indirect_encode_pbr_phase2_pso_ = makeComputePSO(@"indirect_encode_pbr_phase2_kernel");
        rvt_feedback_pso_ = makeComputePSO(@"rvt_feedback_kernel");
        indirect_arg_buf_ = nil;
        indirect_encode_arg_buf_ = nil;
        motion_vec_pso_ = makeComputePSO(@"compute_motion_vectors_kernel");
        froxel_inject_pso_ = makeComputePSO(@"volumetric_fog_inject_kernel");
        froxel_integrate_pso_ = makeComputePSO(@"volumetric_fog_integrate_kernel");
        rt_trace_pso_ = makeComputePSO(@"rt_shadows_reflections_gi_kernel");
        rt_multi_bounce_pso_ = makeComputePSO(@"rt_multi_bounce_gi_kernel");
        rt_restir_temporal_pso_ = makeComputePSO(@"rt_restir_temporal_kernel");
        rt_restir_spatial_pso_ = makeComputePSO(@"rt_restir_spatial_kernel");
        rt_svgf_temporal_pso_ = makeComputePSO(@"rt_svgf_temporal_kernel");
        rt_svgf_atrous_pso_ = makeComputePSO(@"rt_svgf_atrous_kernel");
        rt_copy_gbuf_pso_ = makeComputePSO(@"rt_copy_gbuffer_history_kernel");
        vsm_mark_pso_ = makeComputePSO(@"vsm_mark_pages_kernel");
        particle_sim_pso_ = makeComputePSO(@"particle_sim_kernel");
        cloud_noise_3d_pso_ = makeComputePSO(@"cloud_noise_3d_kernel");
        ocean_wave_compute_pso_ = makeComputePSO(@"ocean_wave_compute_kernel");
        fluid3d_inject_pso_ = makeComputePSO(@"fluid3d_inject_buoyancy_curl_kernel");
        fluid3d_advect_pso_ = makeComputePSO(@"fluid3d_vorticity_advect_kernel");
        fluid3d_div_pso_ = makeComputePSO(@"fluid3d_divergence_kernel");
        fluid3d_jacobi_pso_ = makeComputePSO(@"fluid3d_jacobi_pressure_kernel");
        fluid3d_project_pso_ = makeComputePSO(@"fluid3d_project_kernel");
        ocean_fft_spec_pso_ = makeComputePSO(@"ocean_fft_spectrum_kernel");
        ocean_fft_pass_pso_ = makeComputePSO(@"ocean_fft_radix2_pass_kernel");
        ocean_fft_final_pso_ = makeComputePSO(@"ocean_fft_finalize_kernel");
        brdf_lut_pso_ = makeComputePSO(@"generate_brdf_lut_kernel");
        sky_ibl_bake_pso_ = makeComputePSO(@"bake_sky_cubemap_mip0_kernel");
        sky_ibl_prefilter_pso_ = makeComputePSO(@"prefilter_ibl_cubemap_kernel");
        sparse_gi_gather_pso_ = makeComputePSO(@"sparse_gi_gather_kernel");
        sparse_gi_bilateral_pso_ = makeComputePSO(@"sparse_gi_bilateral_compose_kernel");
        visbuf_clear_pso_ = makeComputePSO(@"visbuf_clear_kernel");
        visbuf_sw_raster_pso_ = makeComputePSO(@"visbuf_sw_raster_kernel");
        visbuf_classify_pso_ = makeComputePSO(@"visbuf_classify_tiles_kernel");
        visbuf_shade_pso_ = makeComputePSO(@"visbuf_shade_kernel");
        cloth_predict_pso_ = makeComputePSO(@"cloth_xpbd_predict_kernel");
        cloth_solve_pso_ = makeComputePSO(@"cloth_xpbd_solve_kernel");
        cloth_apply_pso_ = makeComputePSO(@"cloth_xpbd_apply_kernel");
        groom_hair_sim_pso_ = makeComputePSO(@"groom_hair_sim_kernel");
        gbuffer_contact_sheet_pso_ = makeComputePSO(@"gbuffer_contact_sheet_kernel");
        {
            MTLRenderPipelineDescriptor* vb = [[MTLRenderPipelineDescriptor alloc] init];
            vb.vertexFunction = [library_ newFunctionWithName:@"visbuf_hw_vs"];
            vb.fragmentFunction = [library_ newFunctionWithName:@"visbuf_hw_fs"];
            vb.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
            vb.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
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
            if (blend) {
                d.colorAttachments[0].blendingEnabled = YES;
                d.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
                d.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
                d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                d.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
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
        id<MTLFunction> skyFs = [library_ newFunctionWithName:@"sky_atmosphere_fs"];
        sky_pso_ = makeMRTPSO(@"fullscreen_vs", skyFs, false);
        pbr_opaque_pso_ = makeMRTPSO(@"pbr_vs", pbrFs, false);
        {
            MTLRenderPipelineDescriptor* idesc = [[MTLRenderPipelineDescriptor alloc] init];
            idesc.vertexFunction = [library_ newFunctionWithName:@"pbr_indirect_vs"];
            idesc.fragmentFunction = [library_ newFunctionWithName:@"pbr_indirect_fs"];
            idesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            idesc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
            idesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            idesc.supportIndirectCommandBuffers = YES;
            pbr_indirect_opaque_pso_ = (idesc.vertexFunction && idesc.fragmentFunction) ? buildRenderPSO(idesc) : nil;
        }
        pbr_translucent_pso_ = makeMRTPSO(@"pbr_vs", pbrFs, true);
        pbr_instanced_opaque_pso_ = makeMRTPSO(@"pbr_instanced_vs", pbrFs, false);
        pbr_instanced_translucent_pso_ = makeMRTPSO(@"pbr_instanced_vs", pbrFs, true);
        decal_pso_ = makeSinglePSO(@"decal_vs", @"decal_fs", MTLPixelFormatRGBA16Float, true, false);
        gtao_pso_ = makeSinglePSO(@"fullscreen_vs", @"gtao_fs", MTLPixelFormatR8Unorm, false, false);
        gtao_blur_pso_ = makeSinglePSO(@"fullscreen_vs", @"gtao_blur_fs", MTLPixelFormatR8Unorm, false, false);
        viogi_pso_ = makeSinglePSO(@"fullscreen_vs", @"viogi_composite_fs", MTLPixelFormatRGBA16Float, false, false);
        volumetric_clouds_3d_pso_ = makeSinglePSO(@"fullscreen_vs", @"volumetric_clouds_3d_fs", MTLPixelFormatRGBA16Float, false, false);
        fluid3d_raymarch_pso_ = makeSinglePSO(@"fullscreen_vs", @"fluid3d_raymarch_fs", MTLPixelFormatRGBA16Float, true, false);
        {
            MTLRenderPipelineDescriptor* vpd = [[MTLRenderPipelineDescriptor alloc] init];
            vpd.vertexFunction = [library_ newFunctionWithName:@"object_vel_pick_vs"];
            vpd.fragmentFunction = [library_ newFunctionWithName:@"object_vel_pick_fs"];
            vpd.colorAttachments[0].pixelFormat = MTLPixelFormatRG16Float;
            vpd.colorAttachments[1].pixelFormat = MTLPixelFormatR32Uint;
            vpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            object_vel_pick_pso_ = (vpd.vertexFunction && vpd.fragmentFunction) ? buildRenderPSO(vpd) : nil;
        }
        bloom_thresh_pso_ = makeSinglePSO(@"fullscreen_vs", @"bloom_threshold_fs", MTLPixelFormatRGBA16Float, false, false);
        bloom_down_pso_ = makeSinglePSO(@"fullscreen_vs", @"bloom_down_fs", MTLPixelFormatRGBA16Float, false, false);
        bloom_up_pso_ = makeSinglePSO(@"fullscreen_vs", @"bloom_up_fs", MTLPixelFormatRGBA16Float, false, false);
        hud_pso_ = makeSinglePSO(@"hud_vs", @"hud_fs", MTLPixelFormatBGRA8Unorm, true, false);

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

            sd.vertexFunction = [library_ newFunctionWithName:@"local_shadow_vs"];
            local_shadow_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"point_shadow_vs"];
            point_shadow_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"vsm_page_depth_vs"];
            vsm_page_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"vsm_clear_tile_vs"];
            vsm_clear_tile_pso_ = buildRenderPSO(sd);

            id<MTLFunction> maskedFs = [library_ newFunctionWithName:@"shadow_masked_fs"];
            sd.fragmentFunction = maskedFs;
            sd.vertexFunction = [library_ newFunctionWithName:@"shadow_masked_vs"];
            shadow_masked_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"local_shadow_masked_vs"];
            local_shadow_masked_pso_ = buildRenderPSO(sd);

            sd.vertexFunction = [library_ newFunctionWithName:@"point_shadow_masked_vs"];
            point_shadow_masked_pso_ = buildRenderPSO(sd);
        }

        if (@available(macOS 13.0, *)) {
            meshlet_object_fn_ = [library_ newFunctionWithName:@"meshlet_object_stage"];
            meshlet_mesh_fn_ = [library_ newFunctionWithName:@"meshlet_mesh_stage"];
            if (meshlet_object_fn_ && meshlet_mesh_fn_ && pbrFs) {
                MTLMeshRenderPipelineDescriptor* md = [[MTLMeshRenderPipelineDescriptor alloc] init];
                md.objectFunction = meshlet_object_fn_;
                md.meshFunction = meshlet_mesh_fn_;
                md.fragmentFunction = pbrFs;
                md.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
                md.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
                md.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                md.maxTotalThreadsPerObjectThreadgroup = 32;
                md.maxTotalThreadsPerMeshThreadgroup = 64;
                NSError* merr = nil;
                meshlet_pbr_pso_ = [device_ newRenderPipelineStateWithMeshDescriptor:md
                                                                             options:MTLPipelineOptionNone
                                                                          reflection:nil
                                                                               error:&merr];
            }
        }

        return sky_pso_ && pbr_opaque_pso_ && pbr_translucent_pso_ && pbr_instanced_opaque_pso_ &&
               decal_pso_ && gtao_pso_ && gtao_blur_pso_ && viogi_pso_ &&
               bloom_thresh_pso_ && bloom_down_pso_ && bloom_up_pso_ && taa_tonemap_pso_ && hud_pso_ &&
               shadow_pso_ && local_shadow_pso_ && shadow_masked_pso_ && local_shadow_masked_pso_ &&
               point_shadow_pso_ && point_shadow_masked_pso_;
    }

    void CreateTargets(int w, int h) {
        allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, target_gpu_bytes_);
        target_gpu_bytes_ = 0;

        render_w_ = std::max(16, static_cast<int>(std::lrint(static_cast<float>(w) * render_scale_)));
        render_h_ = std::max(16, static_cast<int>(std::lrint(static_cast<float>(h) * render_scale_)));
        if (render_scale_ >= 0.99f) { render_w_ = w; render_h_ = h; }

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

        offscreen_color_      = makeTex(MTLPixelFormatBGRA8Unorm,  w, h, MTLStorageModeShared,  4);
        depth_tex_            = makeTex(MTLPixelFormatDepth32Float, render_w_, render_h_, MTLStorageModePrivate, 4);
        hdr_color_tex_        = makeTex(MTLPixelFormatRGBA16Float, render_w_, render_h_, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        scene_color_copy_tex_ = makeTex(MTLPixelFormatRGBA16Float, render_w_, render_h_, MTLStorageModePrivate, 8);
        scene_depth_copy_tex_ = makeTex(MTLPixelFormatDepth32Float, render_w_, render_h_, MTLStorageModePrivate, 4);
        normal_rough_tex_     = makeTex(MTLPixelFormatRGBA8Unorm,  render_w_, render_h_, MTLStorageModePrivate, 4, MTLTextureUsageShaderWrite);
        hdr_lit_tex_          = makeTex(MTLPixelFormatRGBA16Float, render_w_, render_h_, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        hdr_cloud_tmp_tex_    = makeTex(MTLPixelFormatRGBA16Float, render_w_, render_h_, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        sparse_gi_raw_tex_    = makeTex(MTLPixelFormatRGBA16Float, render_w_, render_h_, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        visbuf_hw_id_tex_     = makeTex(MTLPixelFormatR32Uint,     render_w_, render_h_, MTLStorageModePrivate, 4);
        visbuf_resolved_depth_tex_ = makeTex(MTLPixelFormatR32Float, render_w_, render_h_, MTLStorageModePrivate, 4, MTLTextureUsageShaderWrite);
        {
            const size_t vb_pix = static_cast<size_t>(std::max(1, render_w_)) * static_cast<size_t>(std::max(1, render_h_));
            visbuf_sw_depth_buf_ = [device_ newBufferWithLength:vb_pix * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
            visbuf_sw_vis_buf_   = [device_ newBufferWithLength:vb_pix * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
            if (!visbuf_stats_buf_) {
                visbuf_stats_buf_ = [device_ newBufferWithLength:16u options:MTLResourceStorageModeShared];
            }
            target_gpu_bytes_ += vb_pix * 8ULL;
        }
        object_vel_tex_       = makeTex(MTLPixelFormatRG16Float,   render_w_, render_h_, MTLStorageModeShared,  4);
        actor_id_tex_         = makeTex(MTLPixelFormatR32Uint,     render_w_, render_h_, MTLStorageModeShared,  4);
        if (!cloud_noise_3d_tex_) {
            MTLTextureDescriptor* cnd = [[MTLTextureDescriptor alloc] init];
            cnd.textureType = MTLTextureType3D;
            cnd.pixelFormat = MTLPixelFormatRGBA8Unorm;
            cnd.width = 64; cnd.height = 64; cnd.depth = 64;
            cnd.mipmapLevelCount = 1;
            cnd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            cnd.storageMode = MTLStorageModePrivate;
            cloud_noise_3d_tex_ = [device_ newTextureWithDescriptor:cnd];
            cloud_noise_3d_baked_ = false;
        }
        taa_hist_tex_[0]      = makeTex(MTLPixelFormatRGBA16Float, w, h, MTLStorageModePrivate, 8);
        taa_hist_tex_[1]      = makeTex(MTLPixelFormatRGBA16Float, w, h, MTLStorageModePrivate, 8);

        int rhw = std::max(1, render_w_ / 2), rhh = std::max(1, render_h_ / 2);
        rt_out_tex_           = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_restir_init_rad_   = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_restir_init_meta_  = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_restir_rad_[0]     = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_restir_rad_[1]     = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_restir_meta_[0]    = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_restir_meta_[1]    = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_restir_initialized_ = false;
        rt_restir_idx_        = 0;
        rt_hist_tex_[0]       = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_hist_tex_[1]       = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_moments_tex_[0]    = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_moments_tex_[1]    = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_denoise_tex_[0]    = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_denoise_tex_[1]    = makeTex(MTLPixelFormatRGBA16Float, rhw, rhh, MTLStorageModePrivate, 8, MTLTextureUsageShaderWrite);
        rt_prev_depth_tex_    = makeTex(MTLPixelFormatR32Float,    rhw, rhh, MTLStorageModePrivate, 4, MTLTextureUsageShaderWrite);
        rt_prev_normal_tex_   = makeTex(MTLPixelFormatRGBA8Unorm,  rhw, rhh, MTLStorageModePrivate, 4, MTLTextureUsageShaderWrite);
        rt_svgf_initialized_  = false;
        rt_svgf_hist_idx_     = 0;

        // MetalFX temporal upscaler targets when render_scale_ < 1.0
        metalfx_scaler_ = nil;
        motion_vec_tex_ = nil;
        upscaled_hdr_tex_ = nil;
        if (render_scale_ < 0.99f) {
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
                    metalfx_scaler_ = [fd newTemporalScalerWithDevice:device_];
                }
            }
        }

        int hw = std::max(1, w / 2), hh = std::max(1, h / 2);
        int qw = std::max(1, w / 4), qh = std::max(1, h / 4);
        int ew = std::max(1, w / 8), eh = std::max(1, h / 8);
        gtao_tex_         = makeTex(MTLPixelFormatR8Unorm,     rhw, rhh, MTLStorageModePrivate, 1);
        gtao_blur_tex_    = makeTex(MTLPixelFormatR8Unorm,     rhw, rhh, MTLStorageModePrivate, 1);
        bloom_down_tex_[0]= makeTex(MTLPixelFormatRGBA16Float, hw, hh, MTLStorageModePrivate, 8);
        bloom_down_tex_[1]= makeTex(MTLPixelFormatRGBA16Float, qw, qh, MTLStorageModePrivate, 8);
        bloom_down_tex_[2]= makeTex(MTLPixelFormatRGBA16Float, ew, eh, MTLStorageModePrivate, 8);
        bloom_up_tex_[1]  = makeTex(MTLPixelFormatRGBA16Float, qw, qh, MTLStorageModePrivate, 8);
        bloom_up_tex_[0]  = makeTex(MTLPixelFormatRGBA16Float, hw, hh, MTLStorageModePrivate, 8);

        // Full mip-chain Hi-Z R32Float depth pyramid at internal render resolution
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
            target_gpu_bytes_ += static_cast<uint64_t>(std::max(1, render_w_)) * static_cast<uint64_t>(std::max(1, render_h_)) * 5ULL;
        }

        allocated_gpu_bytes_ += target_gpu_bytes_;
        taa_initialized_ = false;
        taa_hist_idx_ = 0;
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

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLComputePipelineState> skin_pso_ = nil;
    id<MTLComputePipelineState> meshlet_cull_pso_ = nil;
    id<MTLComputePipelineState> meshlet_cull_compact_pso_ = nil;
    std::vector<id<MTLBuffer>> meshlet_vis_ids_pool_;
    std::vector<id<MTLBuffer>> meshlet_vis_args_pool_;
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
    id<MTLBinaryArchive> binary_archive_ = nil;
    mutable std::mutex custom_pso_mutex_;
    std::string shader_cache_path_;
    bool binary_archive_dirty_ = false;
    bool last_shader_cache_hit_ = false;
    double last_frame_gpu_ms_ = 0.0;
    id<MTLRenderPipelineState> sky_pso_ = nil;
    id<MTLRenderPipelineState> shadow_pso_ = nil;
    id<MTLRenderPipelineState> shadow_masked_pso_ = nil;
    id<MTLRenderPipelineState> local_shadow_pso_ = nil;
    id<MTLRenderPipelineState> local_shadow_masked_pso_ = nil;
    id<MTLRenderPipelineState> point_shadow_pso_ = nil;
    id<MTLRenderPipelineState> point_shadow_masked_pso_ = nil;
    id<MTLRenderPipelineState> vsm_page_pso_ = nil;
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
    id<MTLComputePipelineState> ocean_fft_pass_pso_ = nil;
    id<MTLComputePipelineState> ocean_fft_final_pso_ = nil;
    id<MTLRenderPipelineState> volumetric_clouds_3d_pso_ = nil;
    id<MTLRenderPipelineState> fluid3d_raymarch_pso_ = nil;
    id<MTLRenderPipelineState> object_vel_pick_pso_ = nil;
    id<MTLComputePipelineState> brdf_lut_pso_ = nil;
    id<MTLComputePipelineState> sky_ibl_bake_pso_ = nil;
    id<MTLComputePipelineState> sky_ibl_prefilter_pso_ = nil;
    // Wave 7/8 Metal 3 PSOs & Resources (Tracks 2, 3, 5, 8)
    id<MTLComputePipelineState> sparse_gi_gather_pso_ = nil;
    id<MTLComputePipelineState> sparse_gi_bilateral_pso_ = nil;
    GpuSparseSdfHeader sparse_sdf_hdr_{};
    id<MTLBuffer> sparse_brick_table_buf_ = nil;
    id<MTLBuffer> sparse_brick_pool_buf_ = nil;
    id<MTLBuffer> sparse_probes_buf_ = nil;
    id<MTLBuffer> sparse_probe_hash_buf_ = nil;
    id<MTLTexture> sparse_gi_raw_tex_ = nil;
    id<MTLComputePipelineState> visbuf_clear_pso_ = nil;
    id<MTLComputePipelineState> visbuf_sw_raster_pso_ = nil;
    id<MTLComputePipelineState> visbuf_classify_pso_ = nil;
    id<MTLComputePipelineState> visbuf_shade_pso_ = nil;
    id<MTLRenderPipelineState>  visbuf_hw_pso_ = nil;
    id<MTLRenderPipelineState>  visbuf_depth_resolve_pso_ = nil;
    id<MTLTexture> visbuf_hw_id_tex_ = nil;
    id<MTLTexture> visbuf_resolved_depth_tex_ = nil;
    id<MTLBuffer> visbuf_sw_depth_buf_ = nil;
    id<MTLBuffer> visbuf_sw_vis_buf_ = nil;
    id<MTLBuffer> visbuf_tile_masks_buf_ = nil;
    id<MTLBuffer> visbuf_tex_arg_buf_ = nil;
    id<MTLBuffer> visbuf_stats_buf_ = nil;
    id<MTLBuffer> visbuf_draws_buf_ = nil;
    id<MTLBuffer> visbuf_sw_tasks_buf_ = nil;
    id<MTLBuffer> visbuf_all_verts_buf_ = nil;
    id<MTLBuffer> visbuf_all_meshlets_buf_ = nil;
    id<MTLBuffer> visbuf_all_mverts_buf_ = nil;
    id<MTLBuffer> visbuf_all_mtris_buf_ = nil;
    bool visbuf_enabled_ = false;
    bool visbuf_tile_classify_enabled_ = true;
    bool visbuf_depth_resolve_enabled_ = true;
    GpuVisBufStats last_visbuf_stats_{};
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
    id<MTLTexture> contact_sheet_tex_ = nil;
    id<MTLComputePipelineState> rt_multi_bounce_pso_ = nil;
    id<MTLComputePipelineState> rt_restir_temporal_pso_ = nil;
    id<MTLComputePipelineState> rt_restir_spatial_pso_ = nil;
    id<MTLComputePipelineState> rt_svgf_temporal_pso_ = nil;
    id<MTLComputePipelineState> rt_svgf_atrous_pso_ = nil;
    id<MTLComputePipelineState> rt_copy_gbuf_pso_ = nil;
    id<MTLRenderPipelineState> pbr_opaque_pso_ = nil;
    id<MTLRenderPipelineState> pbr_indirect_opaque_pso_ = nil;
    id<MTLComputePipelineState> indirect_encode_pbr_pso_ = nil;
    id<MTLComputePipelineState> indirect_encode_pbr_phase2_pso_ = nil;
    id<MTLComputePipelineState> rvt_feedback_pso_ = nil;
    id<MTLFunction> meshlet_object_fn_ = nil;
    id<MTLFunction> meshlet_mesh_fn_ = nil;
    id<MTLRenderPipelineState> pbr_translucent_pso_ = nil;
    id<MTLRenderPipelineState> pbr_instanced_opaque_pso_ = nil;
    id<MTLRenderPipelineState> pbr_instanced_translucent_pso_ = nil;
    id<MTLRenderPipelineState> decal_pso_ = nil;
    id<MTLRenderPipelineState> gtao_pso_ = nil;
    id<MTLRenderPipelineState> gtao_blur_pso_ = nil;
    id<MTLRenderPipelineState> viogi_pso_ = nil;
    id<MTLRenderPipelineState> bloom_thresh_pso_ = nil;
    id<MTLRenderPipelineState> bloom_down_pso_ = nil;
    id<MTLRenderPipelineState> bloom_up_pso_ = nil;
    id<MTLRenderPipelineState> taa_tonemap_pso_ = nil;
    id<MTLRenderPipelineState> hud_pso_ = nil;
    id<MTLDepthStencilState> depth_opaque_ = nil;
    id<MTLDepthStencilState> depth_readonly_ = nil;
    id<MTLDepthStencilState> depth_none_ = nil;
    id<MTLDepthStencilState> depth_always_write_ = nil;
    id<MTLSamplerState> linear_sampler_ = nil;
    id<MTLSamplerState> nearest_sampler_ = nil;
    id<MTLSamplerState> clamp_linear_sampler_ = nil;
    id<MTLSamplerState> clamp_nearest_sampler_ = nil;
    id<MTLTexture> offscreen_color_ = nil;
    id<MTLTexture> depth_tex_ = nil;
    id<MTLTexture> scene_color_copy_tex_ = nil;
    id<MTLTexture> scene_depth_copy_tex_ = nil;
    id<MTLTexture> hiz_tex_ = nil;
    id<MTLTexture> global_sdf_tex_ = nil;
    id<MTLTexture> dummy_sdf_tex_ = nil;
    id<MTLTexture> froxel_scatter_tex_ = nil;
    id<MTLTexture> froxel_accum_tex_ = nil;
    id<MTLTexture> dummy_froxel_tex_ = nil;
    id<MTLTexture> rt_out_tex_ = nil;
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
    id<MTLTexture> object_vel_tex_ = nil;
    id<MTLTexture> actor_id_tex_ = nil;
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
    id<MTLBuffer> prev_bone_ring_buf_ = nil;
    std::vector<GpuMat4> prev_bone_scratch_;
    id<MTLTexture> upscaled_hdr_tex_ = nil;
    id<MTLFXTemporalScaler> metalfx_scaler_ = nil;
    id<MTLTexture> hdr_color_tex_ = nil;
    id<MTLTexture> normal_rough_tex_ = nil;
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
    id<MTLTexture> brdf_lut_tex_ = nil;
    bool brdf_lut_baked_ = false;
    bool sky_ibl_valid_ = false;
    float last_ibl_sun_[8] = {};
    uint32_t sky_ibl_frame_ = 0;

    id<MTLBuffer> frame_cb_buf_ = nil;
    id<MTLBuffer> bone_ring_buf_ = nil;
    id<MTLBuffer> delta_ring_buf_ = nil;
    id<MTLBuffer> instance_ring_buf_ = nil;
    id<MTLBuffer> hud_ring_buf_ = nil;
    id<MTLBuffer> decal_cube_buf_ = nil;
    id<MTLBuffer> exposure_hist_buf_ = nil;
    id<MTLBuffer> exposure_state_buf_ = nil;
    id<MTLBuffer> gi_probes_buf_ = nil;
    id<MTLBuffer> clustered_lights_buf_ = nil;
    id<MTLBuffer> cluster_grid_buf_ = nil;
    id<MTLBuffer> cluster_indices_buf_ = nil;
    id<MTLIndirectCommandBuffer> indirect_cmd_buf_ = nil;
    id<MTLIndirectCommandBuffer> indirect_cmd_buf_phase2_ = nil;
    id<MTLBuffer> indirect_arg_buf_ = nil;
    id<MTLBuffer> indirect_encode_arg_buf_ = nil;
    id<MTLBuffer> indirect_encode_arg_buf_phase2_ = nil;
    id<MTLBuffer> indirect_vis_cnt_buf_ = nil;
    id<MTLBuffer> indirect_occluded_buf_ = nil;
    id<MTLBuffer> indirect_occluded_cnt_buf_ = nil;
    id<MTLBuffer> rvt_feedback_buf_ = nil;
    bool rvt_feedback_dispatched_ = false;
    id<MTLBuffer> indirect_records_buf_ = nil;
    id<MTLBuffer> indirect_mesh_refs_buf_ = nil;
    id<MTLBuffer> indirect_uniforms_buf_ = nil;
    id<MTLBuffer> indirect_tex_arg_buf_ = nil;
    id<MTLBuffer> indirect_tex_indices_buf_ = nil;
    id<MTLBuffer> indirect_custom_params_buf_ = nil;
    id<MTLBuffer> indirect_scene_args_buf_ = nil;
    id<MTLBuffer> indirect_counts_buf_ = nil;
    id<MTLBuffer> mpc_uniforms_buf_ = nil;
    std::vector<GpuIndirectDrawRecord> indirect_records_scratch_;
    std::vector<GpuIndirectMeshRefGpu> indirect_mesh_refs_scratch_;
    std::vector<GpuDrawUniforms> indirect_uniforms_scratch_;
    std::vector<GpuIndirectTexIndicesGpu> indirect_tex_indices_scratch_;
    std::vector<GpuCustomMaterialParams> indirect_custom_params_scratch_;
    std::vector<uint64_t> indirect_tex_handles_scratch_;
    std::unordered_map<Uuid7, uint32_t> persistent_scene_slots_;
    std::vector<uint32_t> vsm_page_draws_scratch_;
    GpuIndirectStats last_gpu_driven_stats_{};
    id<MTLBuffer> particle_sim_buf_ = nil;
    id<MTLBuffer> vsm_page_req_buf_ = nil;
    id<MTLBuffer> vsm_page_table_buf_ = nil;
    id<MTLBuffer> dummy_vsm_page_table_buf_ = nil;
    FVioVirtualShadowMap vsm_;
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
    uint32_t rt_svgf_hist_idx_ = 0;
    uint32_t rt_frame_counter_ = 0;
    bool rt_svgf_initialized_ = false;
    uint32_t clustered_light_count_ = 0;
    id<MTLAccelerationStructure> rt_tlas_ = nil;
    id<MTLBuffer> rt_instance_meta_buf_ = nil;
    uint32_t rt_instance_meta_count_ = 0;
    uint64_t rt_tlas_gpu_bytes_ = 0;
    std::unordered_map<Uuid7, uint64_t> rt_blas_gpu_bytes_;
    std::unordered_map<Uuid7, uint32_t> rt_blas_tri_counts_;
    std::unordered_map<Uuid7, uint64_t> texture_gpu_bytes_;
    std::unordered_map<Uuid7, CachedMeshletMesh> meshlet_cache_;
    FVector sdf_bounds_min_ = FVector::ZeroVector;
    FVector sdf_bounds_max_ = FVector::ZeroVector;
    uint64_t sdf_gpu_bytes_ = 0;
    uint32_t hiz_mip_count_ = 1;
    bool has_global_sdf_ = false;
    bool hiz_valid_ = false;
    float render_scale_ = 1.0f;
    int render_w_ = 1280;
    int render_h_ = 720;
    std::unordered_map<Uuid7, id<MTLAccelerationStructure>> rt_blas_cache_;
    std::vector<GpuMat4> bone_scratch_;
    std::vector<GpuMorphDelta> delta_scratch_;
    std::vector<GpuMat4> instance_scratch_;
    std::vector<HudVertexGpu> hud_scratch_;

    struct DedupStaticEntry {
        id<MTLBuffer> vbuf = nil;
        id<MTLBuffer> ibuf = nil;
        uint32_t vcount = 0;
        uint32_t icount = 0;
        bool use_16bit_indices = false;
    };
    struct DedupSkinEntry {
        id<MTLBuffer> base_vbuf = nil;
        id<MTLBuffer> ibuf = nil;
        uint32_t vcount = 0;
        uint32_t icount = 0;
        bool use_16bit_indices = false;
    };
    std::unordered_map<uint64_t, DedupStaticEntry> dedup_static_cache_;
    std::unordered_map<uint64_t, DedupSkinEntry> dedup_skin_cache_;
    std::unordered_map<Uuid7, CachedMeshBuffers> mesh_cache_;
    std::unordered_map<Uuid7, CachedSkinnedAsset> skin_asset_cache_;
    std::unordered_map<Uuid7, id<MTLTexture>> texture_cache_;
    std::unordered_map<Uuid7, id<MTLRenderPipelineState>> custom_material_psos_;
    std::unordered_map<size_t, id<MTLRenderPipelineState>> custom_pso_by_src_hash_;
    std::unordered_map<Uuid7, id<MTLRenderPipelineState>> custom_material_indirect_psos_;
    std::unordered_map<size_t, id<MTLRenderPipelineState>> custom_indirect_pso_by_src_hash_;
    std::unordered_map<Uuid7, id<MTLRenderPipelineState>> custom_meshlet_psos_;
    std::unordered_map<size_t, id<MTLRenderPipelineState>> custom_meshlet_pso_by_src_hash_;
    std::vector<PassTimingEntry> last_pass_timings_;
    uint64_t target_gpu_bytes_ = 0;
    uint64_t allocated_gpu_bytes_ = 0;
    uint32_t taa_hist_idx_ = 0;
    bool taa_initialized_ = false;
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
        if (@available(macOS 12.0, *)) {
            cap.supports_raytracing = (!cap.is_paravirtual && [dev supportsRaytracing]) ? true : false;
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

} // namespace ooovio
