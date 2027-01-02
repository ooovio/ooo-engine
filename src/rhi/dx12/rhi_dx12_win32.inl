// Complete Direct3D 12 (SM 6.5 DXC + Wave 5/6/7/8 AAA Pipeline + DXR 1.1 + CUDA Interop)
// Included by src/rhi/dx12/rhi_dx12.cpp under #ifdef _WIN32.

#include <dxcapi.h>
#include <array>
#include <chrono>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_set>

#undef RegisterClass
#undef CreateDirectory
#undef GetObject
#undef PlaySound
#include "ue/Engine/Engine.h"
#include "ue/Hash/Blake3.h"
#include "ooo/vio_gpu_scene.h"
#include "ooo/vio_virtual_texture.h"
#include "ooo/vio_volumetrics_fluid.h"
#include "ooo/vio_vsm.h"

namespace ooo {

namespace {

static std::atomic<uint32_t> g_dx12_validation_errors{0u};
static std::atomic<uint32_t> g_dx12_validation_warnings{0u};
static std::atomic<uint32_t> g_dx12_last_debug_hresult{0u};
static std::atomic<bool> g_dx12_debug_layer_active{false};
static std::atomic<bool> g_dx12_gbv_active{false};
static std::atomic<bool> g_dx12_agility_factory_active{false};

// Local GUID definitions so Agility SDK / Debug activation links cleanly on any Windows SDK.
static const GUID kOooClsidD3D12Debug = {
    0xf2352aeb, 0xdd84, 0x49fe, {0xb9, 0x7b, 0xa9, 0xdc, 0xfd, 0xcc, 0x1b, 0x4f}
};
static const GUID kOooClsidD3D12SDKConfiguration = {
    0x7cda6aca, 0xa03e, 0x49c8, {0x94, 0x58, 0x03, 0x34, 0xd2, 0x0e, 0x07, 0xce}
};

void BuildFontAtlasR8(std::vector<uint8_t>& out, int& out_w, int& out_h) {
    const auto& atlas = FVioFontAtlas::GetDefault();
    out_w = atlas.Width();
    out_h = atlas.Height();
    out = atlas.PixelsR8();
}

struct alignas(16) SkinParamsCB {
    uint32_t vertex_count;
    uint32_t bone_count;
    uint32_t morph_delta_count;
    uint32_t pad;
};

struct alignas(16) HudVertexGpu {
    float pos[2];
    float uv[2];
    float color[4];
    uint32_t is_text;
    uint32_t pad[3];
};

struct alignas(16) PickVelCBData {
    GpuMat4 prev_model;
    uint32_t pick_info[4];
};

struct alignas(16) IndirectCullCBData {
    float planes[6][4];
    uint32_t counts[4];
};

struct alignas(16) GpuIndirectRecordData {
    GpuMat4 model;
    float bound_center_radius[4];
    uint32_t cmd_info[4];
};

struct alignas(16) VisBufDrawDescData {
    GpuMat4 model;
    float base_color[4];
    float mat_params[4];
    float bound_center_radius[4];
    uint32_t mesh_offsets[4];
    uint32_t tex_indices[4];
    uint32_t meshlet_range[4]; // x=local_meshlet_count, y=prefix_meshlet_start, z=draw_idx, w=packed meta
};
static_assert(sizeof(VisBufDrawDescData) == 160, "VisBufDrawDescData must match HLSL VisBufDrawDescHlsl");

struct alignas(16) VisBufSwTaskData {
    uint32_t draw_idx;
    uint32_t local_meshlet_idx;
    uint32_t global_meshlet_idx;
    uint32_t pad;
};

struct alignas(16) VisBufVertexData {
    float pos_u[4];
    float norm_v[4];
    float color[4];
};

struct alignas(16) VisBufCBData {
    uint32_t dims_counts[4];
    uint32_t tile_flags[4];
    float cam_pos[4];
    float sun_dir[4];
    float sun_col[4];
    float sky_col[4];
    GpuMat4 view_proj;
    float frustum_planes[6][4];
    uint32_t bindless_indices[4];
    uint32_t bindless_indices2[4];
    float proj_depth_params[4]; // x=curr_sz, y=curr_near_eq, z=jitter_x, w=jitter_y
    float eye_clip[4];          // curr_eye_clip for arbitrary projections
    float lod_params[4];        // x=proj_y_scale, y=cluster_error_px, zw=pad
};
static_assert(sizeof(VisBufCBData) == 336, "VisBufCBData must match HLSL VisBufCB");

struct alignas(16) SparseSdfCBData {
    float grid_min_voxel[4];
    int32_t brick_min_cnt[4];
    uint32_t brick_grid_dims[4];
    float probe_params[4];
};

struct alignas(16) SparseAtrousCBData {
    uint32_t params[4];
};

struct alignas(16) SdfGiCBData {
    float bmin[4];       // xyz=SDF world bounds min, w=has_sdf
    float bmax[4];       // xyz=SDF world bounds max, w=write_probes_uav
    float probe_bmin[4]; // xyz=GI probe grid bounds min
    float probe_bmax[4]; // xyz=GI probe grid bounds max
    uint32_t dims[4];    // xyz=nx,ny,nz, w=total
};
static_assert(sizeof(SdfGiCBData) == 80, "SdfGiCBData must match HLSL SdfGiCB (80B)");

struct alignas(16) SurfaceCacheCBData {
    float bmin[4];
    float bmax[4];
    uint32_t dims[4];
};

struct alignas(16) MeshletCullCBData {
    float frustum[6][4];
    float lod[4];
    uint32_t counts[4];
};

struct alignas(16) SubstrateWpoCBData {
    float wpo_params[4];
    float wpo_wind_dir[4];
    float coat[4];
    float absorb[4];
    float hair[4];
    float refract[4];
    float vt[4];
};

struct alignas(16) VsmClipmapCBData {
    GpuMat4 vp[4];
    float dists[4];
    float atlas[4];
};

struct alignas(16) SvgfParamsCBData {
    float temporal[4];
    float atrous[4];
};

struct alignas(16) FluidSimCBData {
    uint32_t dims[4];
    float params[4];
    float inj_pos_r[4];
    float inj_val[4];
};

struct alignas(16) GpuRtInstanceMetaData {
    float albedo_rough[4];
    float emissive_flags[4];
};

struct alignas(16) GpuRtInstanceGeomDX12 {
    uint32_t vb_srv_idx;    // offset 0  -> HLSL buf_srv_indices.x
    uint32_t ib_srv_idx;    // offset 4  -> HLSL buf_srv_indices.y
    uint32_t tex_srv_idx;   // offset 8  -> HLSL buf_srv_indices.z
    uint32_t first_index;   // offset 12 -> HLSL buf_srv_indices.w
    uint32_t index_end;     // offset 16 -> HLSL geom_flags.x
    uint32_t vertex_count;  // offset 20 -> HLSL geom_flags.y
    uint32_t flags;         // offset 24 -> HLSL geom_flags.z (bit0: has_tex, bit1: use_16bit, bit2: is_hw_srgb, bit3: valid_geom, bit4: masked)
    uint32_t pad0;          // offset 28 -> HLSL geom_flags.w
    float tint_scale[4];    // offset 32 -> HLSL tint_scale (rgb = base tint, w = max world instance scale)
};
static_assert(sizeof(GpuRtInstanceGeomDX12) == 48, "GpuRtInstanceGeomDX12 must be 48B");
static_assert(offsetof(GpuRtInstanceGeomDX12, first_index) == 12, "first_index must match HLSL buf_srv_indices.w");
static_assert(offsetof(GpuRtInstanceGeomDX12, index_end) == 16, "index_end must match HLSL geom_flags.x");
static_assert(offsetof(GpuRtInstanceGeomDX12, vertex_count) == 20, "vertex_count must match HLSL geom_flags.y");
static_assert(offsetof(GpuRtInstanceGeomDX12, flags) == 24, "flags must match HLSL geom_flags.z");
static_assert(offsetof(GpuRtInstanceGeomDX12, tint_scale) == 32, "tint_scale must match HLSL tint_scale");

struct alignas(16) RtDirectParamsDX12 {
    uint32_t u0[4]; // x=frame_counter, y=light_count, z=flags/reset/resolve_mask, w=temporal_or_radius
    float    f0[4]; // x=sun_tan_half_angle, y=fade_start_cm, z=fade_end_cm, w=max_dist_cm
};
static_assert(sizeof(RtDirectParamsDX12) == 32, "RtDirectParamsDX12 must match HLSL RtDirectParamsCB (32B)");

struct RtSubmeshKeyDX12 {
    Uuid7    mesh_id;
    uint32_t first_index = 0;
    uint32_t index_count = 0;
    bool operator==(const RtSubmeshKeyDX12& o) const {
        return mesh_id == o.mesh_id && first_index == o.first_index && index_count == o.index_count;
    }
};
struct RtSubmeshKeyDX12Hash {
    size_t operator()(const RtSubmeshKeyDX12& k) const {
        size_t h = std::hash<Uuid7>{}(k.mesh_id);
        h ^= (static_cast<size_t>(k.first_index) << 32) ^ static_cast<size_t>(k.index_count) ^ 0x9e3779b97f4a7c15ULL;
        return h;
    }
};

struct alignas(16) ClusterInfoCBData {
    uint32_t info[4];
};

struct alignas(16) PostExtraCBData {
    float ext[4];
};

struct alignas(16) GpuMeshletDX12 {
    uint32_t vertex_offset;
    uint32_t vertex_count;
    uint32_t triangle_offset;
    uint32_t triangle_count;
    float bound_center[3];
    float bound_radius;
    float cone_axis[3];
    float cone_cutoff;
    float lod_error;
    float parent_error;
    uint32_t lod_mat_packed;
    uint32_t group_id;
};

struct alignas(16) ClothHairCBData {
    float gravity_dt[4];
    float wind_param[4];
    float sphere_col[4];
    uint32_t counts[4];
};

struct alignas(16) OceanParamsCBData {
    uint32_t grid_size;
    float patch_size_cm;
    float wind_speed_mps;
    float time_s;
    float wind_dir[2];
    float choppiness;
    float foam_threshold;
};

struct alignas(16) OceanFftPassCBData {
    uint32_t grid_size;
    uint32_t stage;
    uint32_t direction;
    uint32_t pad;
};

static std::string WideToUtf8(const wchar_t* ws) {
    if (!ws || !*ws) return {};
    int needed = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

static std::wstring Utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (needed <= 1) return {};
    std::wstring out(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), needed);
    return out;
}

static D3D12_HEAP_PROPERTIES MakeHeapProps(D3D12_HEAP_TYPE type) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = type;
    hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    hp.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    return hp;
}

static D3D12_RESOURCE_DESC MakeBufferDesc(UINT64 bytes, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = std::max<UINT64>(bytes, 16u);
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    return rd;
}

static D3D12_RESOURCE_BARRIER MakeTransition(ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    return b;
}

static D3D12_RESOURCE_BARRIER MakeSubresTransition(ID3D12Resource* res, UINT subres, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = subres;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    return b;
}

static D3D12_RESOURCE_BARRIER MakeUavBarrier(ID3D12Resource* res) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    return b;
}

static DXGI_FORMAT MapCompressedFormatToDXGI(ECompressedTexFormat fmt, bool is_srgb = false) {
    switch (fmt) {
        case ECompressedTexFormat::BC1_DXT1: return is_srgb ? DXGI_FORMAT_BC1_UNORM_SRGB : DXGI_FORMAT_BC1_UNORM;
        case ECompressedTexFormat::BC3_DXT5: return is_srgb ? DXGI_FORMAT_BC3_UNORM_SRGB : DXGI_FORMAT_BC3_UNORM;
        case ECompressedTexFormat::BC4_ATI1: return DXGI_FORMAT_BC4_UNORM;
        case ECompressedTexFormat::BC5_ATI2: return DXGI_FORMAT_BC5_UNORM;
        case ECompressedTexFormat::BC7:      return is_srgb ? DXGI_FORMAT_BC7_UNORM_SRGB : DXGI_FORMAT_BC7_UNORM;
        default:                             return DXGI_FORMAT_UNKNOWN;
    }
}

static uint16_t FloatToHalfDX12(float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1u))) >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | ((mant + 0x00001000u) >> 13u));
}

static float SrgbByteToLinearDX12(uint8_t b) {
    const float s = static_cast<float>(b) * (1.0f / 255.0f);
    return (s <= 0.04045f) ? (s * (1.0f / 12.92f)) : std::pow((s + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static uint8_t LinearToSrgbByteDX12(float l) {
    const float c = std::clamp(l, 0.0f, 1.0f);
    const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(static_cast<int>(s * 255.0f + 0.5f), 0, 255));
}

static std::string ComputeDxilCacheKey(const std::string& src, const char* entry, const char* target) {
    OooBlake3Hasher h;
    ooo_blake3_init(&h);
    ooo_blake3_update(&h, src.data(), src.size());
    ooo_blake3_update(&h, "|", 1);
    ooo_blake3_update(&h, entry, std::strlen(entry));
    ooo_blake3_update(&h, "|", 1);
    ooo_blake3_update(&h, target, std::strlen(target));
    uint8_t digest[32];
    ooo_blake3_finalize(&h, digest, 32);
    static const char kHex[] = "0123456789abcdef";
    std::string hex(32, '0');
    for (int i = 0; i < 16; ++i) {
        hex[static_cast<size_t>(i * 2)]     = kHex[(digest[i] >> 4) & 0xF];
        hex[static_cast<size_t>(i * 2 + 1)] = kHex[digest[i] & 0xF];
    }
    return hex;
}

// Dynamic dxcompiler.dll loader (zero static import lib dependency).
class RuntimeDxcCompiler {
public:
    using DxcCreateInstanceFn = HRESULT(WINAPI*)(REFCLSID rclsid, REFIID riid, LPVOID* ppv);

    bool Initialize() {
        if (ready_) return true;
        mod_ = LoadLibraryW(L"dxcompiler.dll");
        if (!mod_) {
            namespace fs = std::filesystem;
            std::error_code ec;
            fs::path kits_bin("C:\\Program Files (x86)\\Windows Kits\\10\\bin");
            if (fs::is_directory(kits_bin, ec)) {
                std::vector<fs::path> versions;
                for (const auto& e : fs::directory_iterator(kits_bin, ec)) {
                    if (e.is_directory(ec)) versions.push_back(e.path());
                }
                std::sort(versions.rbegin(), versions.rend());
                for (const auto& v : versions) {
                    fs::path dll = v / "x64" / "dxcompiler.dll";
                    if (fs::is_regular_file(dll, ec)) {
                        mod_ = LoadLibraryW(dll.c_str());
                        if (mod_) break;
                    }
                }
            }
        }
        if (!mod_) return false;
        create_fn_ = reinterpret_cast<DxcCreateInstanceFn>(GetProcAddress(mod_, "DxcCreateInstance"));
        if (!create_fn_) { FreeLibrary(mod_); mod_ = nullptr; return false; }
        if (FAILED(create_fn_(CLSID_DxcUtils, IID_PPV_ARGS(&utils_))) ||
            FAILED(create_fn_(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler_)))) {
            utils_.Reset(); compiler_.Reset();
            FreeLibrary(mod_); mod_ = nullptr;
            return false;
        }
        ready_ = true;
        return true;
    }

    void Shutdown() {
        compiler_.Reset();
        utils_.Reset();
        create_fn_ = nullptr;
        if (mod_) { FreeLibrary(mod_); mod_ = nullptr; }
        ready_ = false;
    }

    bool IsReady() const { return ready_; }

    bool CreateThreadCompiler(ComPtr<IDxcCompiler3>& out_comp) const {
        if (!ready_ || !create_fn_) return false;
        return SUCCEEDED(create_fn_(CLSID_DxcCompiler, IID_PPV_ARGS(&out_comp))) && out_comp != nullptr;
    }

    bool CompileFromSourceWithLocal(const std::string& hlsl_src,
                                    const char* entry,
                                    const char* target,
                                    std::vector<uint8_t>& out_dxil,
                                    IDxcCompiler3* comp,
                                    std::string* out_err = nullptr) const {
        out_dxil.clear();
        if (!ready_ || !comp) return false;

        DxcBuffer src_buf{};
        src_buf.Ptr = hlsl_src.data();
        src_buf.Size = hlsl_src.size();
        src_buf.Encoding = DXC_CP_UTF8;

        std::wstring wentry = Utf8ToWide(entry);
        std::wstring wtarget = Utf8ToWide(target);
        LPCWSTR args[] = {
            L"-E", wentry.c_str(),
            L"-T", wtarget.c_str(),
            L"-O3",
            L"-HV", L"2021"
        };

        ComPtr<IDxcResult> result;
        HRESULT hr = comp->Compile(&src_buf, args, _countof(args), nullptr, IID_PPV_ARGS(&result));
        if (FAILED(hr) || !result) {
            if (out_err) *out_err = "IDxcCompiler3::Compile failed";
            return false;
        }

        HRESULT status = E_FAIL;
        result->GetStatus(&status);
        if (FAILED(status)) {
            ComPtr<IDxcBlobUtf8> err_blob;
            if (SUCCEEDED(result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&err_blob), nullptr)) && err_blob && err_blob->GetStringLength() > 0) {
                if (out_err) *out_err = std::string(err_blob->GetStringPointer(), err_blob->GetStringLength());
            }
            return false;
        }

        ComPtr<IDxcBlob> obj;
        if (FAILED(result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&obj), nullptr)) || !obj || obj->GetBufferSize() == 0) {
            return false;
        }
        out_dxil.resize(obj->GetBufferSize());
        std::memcpy(out_dxil.data(), obj->GetBufferPointer(), obj->GetBufferSize());
        return true;
    }

    bool CompileFromSource(const std::string& hlsl_src,
                           const char* entry,
                           const char* target,
                           std::vector<uint8_t>& out_dxil,
                           std::string* out_err = nullptr) {
        return CompileFromSourceWithLocal(hlsl_src, entry, target, out_dxil, compiler_.Get(), out_err);
    }

private:
    HMODULE mod_ = nullptr;
    DxcCreateInstanceFn create_fn_ = nullptr;
    ComPtr<IDxcUtils> utils_;
    ComPtr<IDxcCompiler3> compiler_;
    bool ready_ = false;
};

struct CachedDX12Mesh {
    ComPtr<ID3D12Resource> vb;
    ComPtr<ID3D12Resource> ib;
    ComPtr<ID3D12Resource> prev_vb;
    uint32_t vertex_count = 0;
    uint32_t index_count = 0;
    uint64_t revision = 0;
    uint64_t gpu_bytes = 0;
    DXGI_FORMAT index_format = DXGI_FORMAT_R32_UINT;
    uint32_t index_stride = 4;
    bool owns_ib = true;
    bool dedup_shared = false;
    bool is_skinned_inst = false;
    bool has_prev_pos = false;
    bool prev_pose_valid = false;
    Uuid7 bound_asset_id;
    uint64_t bound_asset_revision = 0;
    uint64_t last_skinned_frame = 0;
    uint64_t last_drawn_frame = 0;
    uint64_t deform_revision = 0;
    uint64_t last_pose_morph_hash = 0;
    uint32_t vb_srv_index = UINT_MAX;
    uint32_t ib_srv_index = UINT_MAX;
    FBox local_bounds;
};

struct CachedDX12SkinnedAsset {
    ComPtr<ID3D12Resource> base_vb;
    ComPtr<ID3D12Resource> ib;
    uint32_t vertex_count = 0;
    uint32_t index_count = 0;
    DXGI_FORMAT index_format = DXGI_FORMAT_R32_UINT;
    uint32_t index_stride = 4;
    uint64_t upload_revision = 0;
    uint64_t gpu_bytes = 0;
    bool dedup_shared = false;
    FBox local_bounds;
};

struct VsmCasterKeyDX12 {
    uint32_t actor_pick_id = 0;
    Uuid7    mesh_id;
    uint32_t first_index = 0;
    uint32_t index_count = 0;
    uint32_t ordinal = 0;
    bool operator==(const VsmCasterKeyDX12& o) const {
        return actor_pick_id == o.actor_pick_id && mesh_id == o.mesh_id &&
               first_index == o.first_index && index_count == o.index_count && ordinal == o.ordinal;
    }
};

struct VsmCasterKeyDX12Hash {
    size_t operator()(const VsmCasterKeyDX12& k) const {
        size_t h = static_cast<size_t>(k.actor_pick_id) * 14695981039346656037ULL;
        h ^= std::hash<Uuid7>{}(k.mesh_id) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (static_cast<size_t>(k.first_index) << 32) ^ static_cast<size_t>(k.index_count);
        h ^= static_cast<size_t>(k.ordinal) * 1099511628211ULL;
        return h;
    }
};

struct VsmCasterRecordDX12 {
    uint64_t state_hash = 0;
    FBox world_bounds;
    std::vector<FBox> instance_bounds;
    std::vector<uint64_t> instance_hashes;
};

static inline void ExpandBoxPointDX12(FBox& box, const FVector& p) {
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

static inline FBox TransformLocalBoxDX12(const FBox& local, const GpuMat4& m) {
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
                ExpandBoxPointDX12(out, FVector(wx, wy, wz));
            }
        }
    }
    return out;
}

struct DedupMeshEntry {
    ComPtr<ID3D12Resource> vb;
    ComPtr<ID3D12Resource> ib;
    uint64_t vbytes = 0;
    uint64_t ibytes = 0;
    DXGI_FORMAT index_format = DXGI_FORMAT_R32_UINT;
    uint32_t index_stride = 4;
};

struct PrevOccluderBounds {
    float min_x = 0, max_x = 0, min_y = 0, max_y = 0, max_z = 1.0f;
};

static std::string ComputeContentHashHex(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    OooBlake3Hasher h;
    ooo_blake3_init(&h);
    if (a && a_bytes > 0) ooo_blake3_update(&h, a, a_bytes);
    if (b && b_bytes > 0) ooo_blake3_update(&h, b, b_bytes);
    uint8_t digest[32];
    ooo_blake3_finalize(&h, digest, 32);
    static const char kHex[] = "0123456789abcdef";
    std::string hex(64, '0');
    for (int i = 0; i < 32; ++i) {
        hex[static_cast<size_t>(i * 2)]     = kHex[(digest[i] >> 4) & 0xF];
        hex[static_cast<size_t>(i * 2 + 1)] = kHex[digest[i] & 0xF];
    }
    return hex;
}

struct CachedDX12Texture {
    ComPtr<ID3D12Resource> tex;
    uint32_t srv_index = 0;
    uint64_t gpu_bytes = 0;
    int w = 0;
    int h = 0;
    uint32_t mip_levels = 1;
    DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM;
    bool is_hw_srgb = false;
};

struct CachedDX12Meshlet {
    FVioMeshletMesh cpu;
    std::vector<VisBufVertexData> verts;
    std::vector<uint32_t> mtris_u32;
    ComPtr<ID3D12Resource> meshlets_buf;
    ComPtr<ID3D12Resource> vbuf;
    ComPtr<ID3D12Resource> vidx_buf;
    ComPtr<ID3D12Resource> tidx_buf;
    ComPtr<ID3D12Resource> vis_buf;
};

static std::string ReadTextFile(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const std::streamoff sz = f.tellg();
    if (sz <= 0) return {};
    std::string out(static_cast<size_t>(sz), '\0');
    f.seekg(0, std::ios::beg);
    if (!f.read(out.data(), sz)) return {};
    return out;
}

} // namespace

uint32_t GetLastDX12ValidationErrorCount() {
    return g_dx12_validation_errors.load(std::memory_order_acquire);
}

DX12ValidationDiagnostics GetLastDX12ValidationDiagnostics() {
    DX12ValidationDiagnostics diag{};
    diag.debug_layer_active = g_dx12_debug_layer_active.load(std::memory_order_acquire);
    diag.gbv_active = g_dx12_gbv_active.load(std::memory_order_acquire);
    diag.agility_sdk_factory_active = g_dx12_agility_factory_active.load(std::memory_order_acquire);
    diag.validation_errors = g_dx12_validation_errors.load(std::memory_order_acquire);
    diag.validation_warnings = g_dx12_validation_warnings.load(std::memory_order_acquire);
    diag.last_debug_hresult = g_dx12_last_debug_hresult.load(std::memory_order_acquire);
    return diag;
}

DX12DeviceInfo QueryDX12DeviceInfo() {
    DX12DeviceInfo info;
    if (const char* fw = std::getenv("OOO_DX12_FORCE_WARP"); fw && fw[0] == '1') {
        return info;
    }
    ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return info;

    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0;
         factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)) != DXGI_ERROR_NOT_FOUND;
         ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        adapter->GetDesc1(&desc);
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) { adapter.Reset(); continue; }
        info.adapter_count++;
        if (!info.available) {
            ComPtr<ID3D12Device> test_dev;
            if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&test_dev)))) {
                info.available = true;
                info.adapter_name = WideToUtf8(desc.Description);
                info.vendor_id = desc.VendorId;
                info.device_id = desc.DeviceId;
                info.dedicated_video_mem = static_cast<uint64_t>(desc.DedicatedVideoMemory);
                info.feature_level_major = 12;
                info.feature_level_minor = 1;
                D3D12_FEATURE_DATA_D3D12_OPTIONS5 opt5{};
                if (SUCCEEDED(test_dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opt5, sizeof(opt5)))) {
                    info.raytracing_supported = (opt5.RaytracingTier != D3D12_RAYTRACING_TIER_NOT_SUPPORTED);
                }
#ifdef OOO_ENABLE_CUDA
                info.cuda_interop_supported = (desc.VendorId == 0x10DEu) && QueryCudaDeviceInfo().available;
#endif
            }
        }
        adapter.Reset();
    }
    return info;
}

class DX12RHIDevice final : public IRHIDevice {
public:
    DX12RHIDevice() = default;
    ~DX12RHIDevice() override { Shutdown(); }

    RHIBackendType BackendType() const override { return RHIBackendType::DirectX12; }
    std::string DeviceName() const override { return device_name_; }

    bool Initialize(int width, int height, bool headless, void* native_handle) override {
        width_ = std::max(1, width);
        height_ = std::max(1, height);
        headless_ = headless;
        hwnd_ = static_cast<HWND>(native_handle);
        g_dx12_validation_errors.store(0u, std::memory_order_release);
        g_dx12_validation_warnings.store(0u, std::memory_order_release);
        g_dx12_last_debug_hresult.store(0u, std::memory_order_release);
        g_dx12_debug_layer_active.store(false, std::memory_order_release);
        g_dx12_gbv_active.store(false, std::memory_order_release);
        g_dx12_agility_factory_active.store(false, std::memory_order_release);
        debug_layer_enabled_ = false;
        gbv_enabled_ = false;
        agility_sdk_factory_active_ = false;

        const bool want_debug = []() {
            const char* dbg = std::getenv("OOO_DX12_DEBUG");
            return dbg && dbg[0] == '1';
        }();
        const bool want_gbv = []() {
            const char* gbv = std::getenv("OOO_DX12_GBV");
            return gbv && gbv[0] == '1';
        }();
        const bool require_debug = []() {
            const char* req = std::getenv("OOO_DX12_REQUIRE_DEBUG");
            return req && req[0] == '1';
        }();

        UINT factory_flags = 0;
        if (want_debug) {
            HRESULT dhr = E_FAIL;
            ComPtr<ID3D12Debug> debug_ctrl;

#ifdef __ID3D12SDKConfiguration1_INTERFACE_DEFINED__
            // Try Agility SDK isolated device factory first so bundled D3D12\d3d12SDKLayers.dll can load
            // even without system-wide Windows Graphics Tools installed.
            ComPtr<ID3D12SDKConfiguration1> sdk_cfg1;
            HRESULT shr = D3D12GetInterface(kOooClsidD3D12SDKConfiguration, IID_PPV_ARGS(&sdk_cfg1));
            if (SUCCEEDED(shr) && sdk_cfg1) {
                std::string sdk_path = ".\\D3D12\\";
                std::error_code ec;
                const std::filesystem::path exe_sdk = GetCurrentExeDirDX12() / "D3D12";
                if (std::filesystem::is_directory(exe_sdk, ec)) {
                    sdk_path = exe_sdk.string();
                    if (!sdk_path.empty() && sdk_path.back() != '\\' && sdk_path.back() != '/') {
                        sdk_path.push_back('\\');
                    }
                }
                constexpr UINT kAgilitySdkVersion = 621u;
                HRESULT fhr = sdk_cfg1->CreateDeviceFactory(kAgilitySdkVersion, sdk_path.c_str(), IID_PPV_ARGS(&device_factory_));
                if (SUCCEEDED(fhr) && device_factory_) {
                    agility_sdk_factory_active_ = true;
                    g_dx12_agility_factory_active.store(true, std::memory_order_release);
                    dhr = device_factory_->GetConfigurationInterface(kOooClsidD3D12Debug, IID_PPV_ARGS(&debug_ctrl));
                    if (FAILED(dhr)) {
                        std::fprintf(stderr, "[DX12Debug] ID3D12DeviceFactory::GetConfigurationInterface(CLSID_D3D12Debug) failed (hr=0x%08lX)\n",
                                     static_cast<unsigned long>(dhr));
                        device_factory_.Reset();
                        agility_sdk_factory_active_ = false;
                        g_dx12_agility_factory_active.store(false, std::memory_order_release);
                    }
                } else {
                    std::fprintf(stderr, "[DX12Debug] ID3D12SDKConfiguration1::CreateDeviceFactory failed (hr=0x%08lX, path=%s)\n",
                                 static_cast<unsigned long>(fhr), sdk_path.c_str());
                }
            }
#endif
            if (!debug_ctrl) {
                dhr = D3D12GetDebugInterface(IID_PPV_ARGS(&debug_ctrl));
            }
            if (SUCCEEDED(dhr) && debug_ctrl) {
                debug_ctrl->EnableDebugLayer();
                factory_flags |= DXGI_CREATE_FACTORY_DEBUG;
                debug_layer_enabled_ = true;
                g_dx12_debug_layer_active.store(true, std::memory_order_release);
                if (want_gbv) {
                    ComPtr<ID3D12Debug1> debug1;
                    if (SUCCEEDED(debug_ctrl.As(&debug1))) {
                        debug1->SetEnableGPUBasedValidation(TRUE);
                        gbv_enabled_ = true;
                        g_dx12_gbv_active.store(true, std::memory_order_release);
                    }
                }
            } else {
                g_dx12_last_debug_hresult.store(static_cast<uint32_t>(dhr), std::memory_order_release);
                std::fprintf(stderr, "[DX12Debug] D3D12GetDebugInterface failed (hr=0x%08lX)\n",
                             static_cast<unsigned long>(dhr));
                if (require_debug) {
                    return false;
                }
            }
        }

        auto createD3D12Device = [&](IUnknown* adp) -> HRESULT {
#ifdef __ID3D12SDKConfiguration1_INTERFACE_DEFINED__
            if (device_factory_) {
                return device_factory_->CreateDevice(adp, D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&device_));
            }
#endif
            return D3D12CreateDevice(adp, D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&device_));
        };

        ComPtr<IDXGIFactory6> factory;
        if (FAILED(CreateDXGIFactory2(factory_flags, IID_PPV_ARGS(&factory)))) return false;

        const bool force_warp = []() {
            const char* fw = std::getenv("OOO_DX12_FORCE_WARP");
            return fw && fw[0] == '1';
        }();
        adapter_vendor_id_ = 0u;
        dxr_tier_ = 0u;
        is_warp_adapter_ = false;
        last_rt_pass_enabled_ = false;
        last_rt_internal_w_ = 0u;
        last_rt_internal_h_ = 0u;
        ComPtr<IDXGIAdapter1> adapter;
        for (UINT i = 0;
             !force_warp && factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)) != DXGI_ERROR_NOT_FOUND;
             ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            adapter->GetDesc1(&desc);
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) { adapter.Reset(); continue; }
            if (SUCCEEDED(createD3D12Device(adapter.Get()))) {
                device_name_ = WideToUtf8(desc.Description);
                adapter_vendor_id_ = desc.VendorId;
                is_warp_adapter_ = false;
                break;
            }
            adapter.Reset();
        }
        if (!device_) {
            ComPtr<IDXGIAdapter> warp;
            if (SUCCEEDED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))) &&
                SUCCEEDED(createD3D12Device(warp.Get()))) {
                device_name_ = "Microsoft Basic Render Driver (D3D12 WARP)";
                adapter_vendor_id_ = 0u;
                is_warp_adapter_ = true;
            } else {
                return false;
            }
        }
        {
            D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5{};
            if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5)))) {
                if (opts5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1) {
                    dxr_tier_ = 11u;
                } else if (opts5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_0) {
                    dxr_tier_ = 10u;
                }
            }
        }

        if (debug_layer_enabled_) {
            device_.As(&info_queue_);
            if (info_queue_) {
                info_queue_->ClearStoredMessages();
            }
        }

        D3D12_COMMAND_QUEUE_DESC qdesc{};
        qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(device_->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&queue_)))) return false;
        if (FAILED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&cmd_alloc_)))) return false;
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            if (FAILED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&frame_cmd_allocs_[s])))) return false;
            frame_fence_vals_[s] = 0u;
            frame_ts_pending_[s] = false;
            frame_ts_sky_ibl_valid_[s] = false;
            frame_ts_seq_[s] = 0u;
        }
        frame_slot_idx_ = 0u;
        submitted_frame_seq_ = 0u;
        completed_gpu_frames_.clear();
        if (FAILED(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cmd_alloc_.Get(), nullptr, IID_PPV_ARGS(&cmd_list_)))) return false;
        cmd_list_->Close();

        if (FAILED(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)))) return false;
        fence_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!fence_event_) return false;

        // Phase 4C: Dedicated DirectX 12 Async Compute Queue + Per-Slot Allocators/CBs (Issue #157)
        {
            D3D12_COMMAND_QUEUE_DESC cqdesc{};
            cqdesc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            bool ac_ok = SUCCEEDED(device_->CreateCommandQueue(&cqdesc, IID_PPV_ARGS(&async_compute_queue_))) &&
                         SUCCEEDED(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&async_compute_fence_)));
            for (uint32_t s = 0; ac_ok && s < kMaxFramesInFlight; ++s) {
                ac_ok &= SUCCEEDED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&async_compute_alloc_[s])));
                async_compute_slot_fence_[s] = 0u;
            }
            if (ac_ok) {
                ac_ok = SUCCEEDED(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, async_compute_alloc_[0].Get(), nullptr, IID_PPV_ARGS(&async_compute_cmd_list_)));
            }
            if (ac_ok) {
                async_compute_cmd_list_->Close();
                async_compute_fence_val_ = 0u;
                auto ac_up = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
                auto ac_rd = MakeBufferDesc(256u);
                for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
                    device_->CreateCommittedResource(&ac_up, D3D12_HEAP_FLAG_NONE, &ac_rd,
                                                     D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                     IID_PPV_ARGS(&async_cluster_cb_[s]));
                }
            } else {
                async_compute_queue_.Reset();
                for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
                    async_compute_alloc_[s].Reset();
                    async_cluster_cb_[s].Reset();
                    async_compute_slot_fence_[s] = 0u;
                }
                async_compute_cmd_list_.Reset();
                async_compute_fence_.Reset();
            }
        }

        // Per-slot GPU timestamp query heap (kMaxFramesInFlight x 64 queries for zero-stall pipelined harvest, Issue #157)
        queue_->GetTimestampFrequency(&timestamp_freq_);
        D3D12_QUERY_HEAP_DESC qhd{};
        qhd.Count = kMaxFramesInFlight * kTsQueriesPerSlot;
        qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        if (SUCCEEDED(device_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&ts_query_heap_)))) {
            auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
            auto rb_rd = MakeBufferDesc(sizeof(uint64_t) * kMaxFramesInFlight * kTsQueriesPerSlot);
            device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_rd,
                                             D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&ts_readback_buf_));
        }

        // Descriptor heaps: RTV (32), DSV (32: 1 main + 3 CSM + 24 point shadow faces + 1 VSM atlas), SRV/UAV (4096)
        D3D12_DESCRIPTOR_HEAP_DESC rtvDesc{};
        rtvDesc.NumDescriptors = 32;
        rtvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        if (FAILED(device_->CreateDescriptorHeap(&rtvDesc, IID_PPV_ARGS(&rtv_heap_)))) return false;
        rtv_step_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

        D3D12_DESCRIPTOR_HEAP_DESC dsvDesc{};
        dsvDesc.NumDescriptors = 32;
        dsvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        if (FAILED(device_->CreateDescriptorHeap(&dsvDesc, IID_PPV_ARGS(&dsv_heap_)))) return false;
        dsv_step_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);

        D3D12_DESCRIPTOR_HEAP_DESC srvDesc{};
        srvDesc.NumDescriptors = kSrvHeapCapacity;
        srvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        srvDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(device_->CreateDescriptorHeap(&srvDesc, IID_PPV_ARGS(&srv_heap_)))) return false;
        srv_step_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

        if (!headless_ && hwnd_) {
            DXGI_SWAP_CHAIN_DESC1 scd{};
            scd.Width = static_cast<UINT>(width_);
            scd.Height = static_cast<UINT>(height_);
            scd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            scd.SampleDesc.Count = 1;
            scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            scd.BufferCount = 2;
            scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
            ComPtr<IDXGISwapChain1> sc1;
            if (SUCCEEDED(factory->CreateSwapChainForHwnd(queue_.Get(), hwnd_, &scd, nullptr, nullptr, &sc1))) {
                sc1.As(&swapchain_);
            }
        }

        dxc_.Initialize();
        hlsl_source_ = ReadTextFile(GetDX12ShaderSourcePath());

        // Detect Shader Model 6.6 + Resource Binding Tier 3 + Typed UAV Load Additional Formats (R16G16B16A16_FLOAT)
        {
            D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_6};
            D3D12_FEATURE_DATA_D3D12_OPTIONS opts0{};
            const bool has_sm66 = SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
                                  sm.HighestShaderModel >= D3D_SHADER_MODEL_6_6;
            const bool has_opts0 = SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts0, sizeof(opts0)));
            const bool has_tier3 = has_opts0 && opts0.ResourceBindingTier >= D3D12_RESOURCE_BINDING_TIER_3;
            visbuf_sm66_supported_ = (has_sm66 && has_tier3);
            visbuf_sm66_enabled_ = visbuf_sm66_supported_;
            // Spec guarantees R16G16B16A16_FLOAT typed UAV loads whenever TypedUAVLoadAdditionalFormats == TRUE (Issue #156: eliminates 16.6 MB hdr_resolve_tmp_)
            typed_uav_load_rgba16f_ = has_opts0 && (opts0.TypedUAVLoadAdditionalFormats == TRUE);
        }

        // Default disk DXIL cache path under temp dir unless overridden
        if (shader_cache_path_.empty()) {
            std::error_code ec;
            shader_cache_path_ = (std::filesystem::temp_directory_path(ec) / "ooo_dxil_cache").string();
        }
        LoadPsoLibraryFromDisk();

        if (!CreatePipelines()) return false;
        if (!CreateDefaultTextures()) return false;
        if (!CreateRenderTargets(width_, height_)) return false;

        auto cb_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto ibl_rd = MakeBufferDesc(256u * 5u);
        if (SUCCEEDED(device_->CreateCommittedResource(&cb_hp, D3D12_HEAP_FLAG_NONE, &ibl_rd,
                                                       D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&ibl_cb_)))) {
            uint8_t* p = nullptr;
            if (SUCCEEDED(ibl_cb_->Map(0, nullptr, reinterpret_cast<void**>(&p))) && p) {
                std::memset(p, 0, 256u * 5u);
                for (int m = 0; m < 5; ++m) {
                    float rough = static_cast<float>(m) / 4.0f;
                    std::memcpy(p + m * 256, &rough, sizeof(float));
                }
                ibl_cb_->Unmap(0, nullptr);
            }
        }
        auto makeRingCb = [&](ComPtr<ID3D12Resource>& out, UINT64 bytes) -> bool {
            auto rrd = MakeBufferDesc(bytes);
            if (FAILED(device_->CreateCommittedResource(&cb_hp, D3D12_HEAP_FLAG_NONE, &rrd,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&out)))) {
                return false;
            }
            void* p = nullptr;
            if (SUCCEEDED(out->Map(0, nullptr, &p)) && p) { std::memset(p, 0, static_cast<size_t>(bytes)); out->Unmap(0, nullptr); }
            return true;
        };
        auto makeZeroCb = [&](ComPtr<ID3D12Resource>& out, UINT64 bytes = 256u) {
            (void)makeRingCb(out, std::max<UINT64>(bytes, 256u));
        };

        substrate_wpo_data_ = SubstrateWpoCBData{};
        substrate_wpo_data_.coat[0] = 0.25f; substrate_wpo_data_.coat[1] = 0.08f; substrate_wpo_data_.coat[2] = 1.5f; substrate_wpo_data_.coat[3] = 0.1f;
        substrate_wpo_data_.hair[1] = -0.12f; substrate_wpo_data_.hair[2] = 0.45f; substrate_wpo_data_.hair[3] = 0.30f;
        substrate_wpo_data_.refract[0] = 1.5f; substrate_wpo_data_.refract[1] = 0.015f; substrate_wpo_data_.refract[2] = 2.0f; substrate_wpo_data_.refract[3] = 0.35f;
        surface_cache_cb_cpu_ = SurfaceCacheCBData{};
        sdf_gi_cb_cpu_ = SdfGiCBData{};

        const UINT64 frame_cb_bytes = (sizeof(GpuFrameConstants) + 255u) & ~255u;
        const UINT64 mpc_cb_bytes = (sizeof(GpuMpcUniforms) + 255u) & ~255u;
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            if (!makeRingCb(frame_cb_[s], frame_cb_bytes)) return false;
            makeRingCb(mpc_cb_[s], mpc_cb_bytes);
            makeZeroCb(point_shadow_cb_[s], 256u);
            makeZeroCb(surface_cache_cb_[s], 256u);
            makeZeroCb(cluster_info_cb_[s], 256u);
            makeZeroCb(clouds_cb_[s], 256u);
            makeZeroCb(fluid_vol_cb_[s], 256u);
            makeZeroCb(sdf_gi_cb_[s], 256u);
            makeRingCb(sparse_atrous_cb_ring_[s], 256u * 4u);
            makeZeroCb(substrate_wpo_cb_[s], 256u);
            if (substrate_wpo_cb_[s]) {
                void* p = nullptr;
                if (SUCCEEDED(substrate_wpo_cb_[s]->Map(0, nullptr, &p)) && p) {
                    std::memcpy(p, &substrate_wpo_data_, sizeof(substrate_wpo_data_));
                    substrate_wpo_cb_[s]->Unmap(0, nullptr);
                }
            }
            makeRingCb(vsm_cb_[s], 512u);
            makeRingCb(vsm_page_vp_cb_[s], 256u * 32u);
            makeRingCb(svgf_cb_ring_[s], 256u * 8u);
            makeRingCb(post_ext_cb_ring_[s], 256u * 8u);
            meshlet_cull_cb_cap_[s] = 256u;
            makeRingCb(meshlet_cull_cb_[s], 256u * meshlet_cull_cb_cap_[s]);
            point_shadow_cb_dirty_[s] = false;
            mpc_cb_dirty_[s] = false;
            surface_cache_cb_dirty_[s] = false;
            sdf_gi_cb_dirty_[s] = false;
            restir_lights_dirty_[s] = false;
            vsm_cb_dirty_[s] = false;
        }
        vsm_cb_cpu_valid_ = false;
        makeZeroCb(sparse_sdf_cb_, 256u);
        // Allocate persistent clustered forward+ buffers
        {
            auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
            auto cl_rd = MakeBufferDesc(1024u * sizeof(GpuClusteredLight));
            auto cg_rd = MakeBufferDesc(3456u * 8u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            auto ci_rd = MakeBufferDesc(3456u * 64u * 4u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            // Create in COMMON state so both D3D12_COMMAND_LIST_TYPE_COMPUTE (async queue) and DIRECT queue
            // share buffers cleanly via D3D12 buffer state promotion/decay with zero debug-layer state hazards.
            device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &cl_rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&clustered_lights_buf_));
            device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &cg_rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&cluster_grid_buf_));
            device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ci_rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&cluster_indices_buf_));
        }
        // Issue #146/#156: VSM 4096x4096 physical depth atlas (67.1 MB) + page table are allocated lazily in EnsureVsmResources() when VSM is active.

        initialized_ = true;
        Telemetry::Get().EmitLog("LogOooDX12", LogSeverity::Display,
            "DirectX 12 SM 6.5 RHI initialized on " + device_name_ + " (" +
            std::to_string(width_) + "x" + std::to_string(height_) +
            ", dxc=" + std::string(dxc_.IsReady() ? "YES" : "FALLBACK") +
            ", dxr_api=" + std::string(SupportsRayTracingApi() ? "YES" : "NO") +
            ", dxr_hw=" + std::string(RayTracingAccelerationTierName(GetRayTracingCapabilities().acceleration_tier)) +
            ", mesh=" + std::string(SupportsMeshShaders() ? "YES" : "NO") +
            ", debug=" + std::string(debug_layer_enabled_ ? "YES" : "NO") +
            ", gbv=" + std::string(gbv_enabled_ ? "YES" : "NO") + ")");
        return true;
    }

    void Resize(int width, int height) override {
        if (!initialized_) return;
        width_ = std::max(1, width);
        height_ = std::max(1, height);
        WaitForGpu();
        if (swapchain_) {
            swapchain_->ResizeBuffers(2, static_cast<UINT>(width_), static_cast<UINT>(height_),
                                      DXGI_FORMAT_B8G8R8A8_UNORM, 0);
        }
        taa_history_valid_ = false;
        rt_temporal_valid_ = false;
        rt_restir_valid_ = false;
        rt_refl_ao_valid_ = false;
        rt_prev_gbuf_valid_ = false;
        CreateRenderTargets(width_, height_);
    }

    void Shutdown() override {
        if (!initialized_) return;
        WaitForGpu();
        DiscardAllAsyncFrameCaptures();
        FlushShaderCache();
        HarvestValidationErrors();
        mesh_cache_.clear();
        skinned_assets_.clear();
        static_mesh_dedup_.clear();
        skinned_asset_dedup_.clear();
        prev_occluders_.clear();
        pending_rvt_feedback_.clear();
        texture_cache_.clear();
        custom_material_psos_.clear();
        custom_material_mrt_psos_.clear();
        meshlet_cache_.clear();
        rt_blas_cache_.clear();
        rt_blas_updatable_.clear();
        rt_submesh_blas_cache_.clear();
        rt_submesh_blas_updatable_.clear();
        rt_tlas_.Reset();
        rt_tlas_scratch_.Reset();
        rt_tlas_inst_buf_.Reset();
        rt_blas_scratch_.Reset();
        rt_inst_meta_buf_.Reset();
        rt_inst_geom_buf_.Reset();
        rt_tlas_cap_ = 0;
        rt_tlas_scratch_cap_ = 0;
        rt_tlas_inst_cap_ = 0;
        rt_inst_meta_cap_ = 0;
        rt_inst_geom_cap_ = 0;
        rt_blas_scratch_cap_ = 0;
        upload_staging_buf_.Reset();
        upload_staging_cap_ = 0;
        pending_tex_uploads_.clear();
        pending_tex_staging_bytes_ = 0u;
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            restir_lights_buf_[s].Reset();
            restir_lights_cap_[s] = 0u;
            restir_lights_dirty_[s] = false;
            rt_direct_cb_[s].Reset();
            frame_transient_bufs_[s].clear();
            frame_cmd_allocs_[s].Reset();
            frame_fence_vals_[s] = 0u;
            frame_ts_passes_slot_[s].clear();
            frame_ts_pending_[s] = false;
            frame_ts_sky_ibl_valid_[s] = false;
            frame_ts_seq_[s] = 0u;
            inst_buf_ring_[s].Reset(); inst_buf_cap_[s] = 0u;
            hud_vb_ring_[s].Reset(); hud_vb_cap_[s] = 0u;
            vsm_pt_staging_[s].Reset();
            vsm_page_req_rb_[s].Reset();
            vsm_req_rb_valid_[s] = false;
            vsm_req_rb_fence_[s] = 0u;
            vsm_cb_[s].Reset(); vsm_page_vp_cb_[s].Reset();
            if (vb_cb_buf_[s] && vb_cb_mapped_[s]) vb_cb_buf_[s]->Unmap(0, nullptr);
            vb_cb_buf_[s].Reset(); vb_cb_mapped_[s] = nullptr;
            if (vb_draws_buf_[s] && vb_draws_mapped_[s]) vb_draws_buf_[s]->Unmap(0, nullptr);
            vb_draws_buf_[s].Reset(); vb_draws_mapped_[s] = nullptr; vb_draws_cap_[s] = 0;
            vb_srv_draws_[s] = UINT_MAX;
            async_cluster_cb_[s].Reset();
            async_compute_alloc_[s].Reset();
            async_compute_slot_fence_[s] = 0u;
            frame_cb_[s].Reset(); mpc_cb_[s].Reset();
            point_shadow_cb_[s].Reset(); surface_cache_cb_[s].Reset();
            cluster_info_cb_[s].Reset(); clouds_cb_[s].Reset(); fluid_vol_cb_[s].Reset(); sdf_gi_cb_[s].Reset();
            sparse_atrous_cb_ring_[s].Reset(); substrate_wpo_cb_[s].Reset();
            svgf_cb_ring_[s].Reset(); post_ext_cb_ring_[s].Reset(); meshlet_cull_cb_[s].Reset(); meshlet_cull_cb_cap_[s] = 0;
            draw_cb_ring_[s].Reset(); pick_cb_ring_[s].Reset(); pt_face_cb_[s].Reset();
            draw_cb_ring_bytes_[s] = 0; pick_cb_ring_bytes_[s] = 0;
            point_shadow_cb_dirty_[s] = false; mpc_cb_dirty_[s] = false;
            surface_cache_cb_dirty_[s] = false; sdf_gi_cb_dirty_[s] = false;
            vsm_cb_dirty_[s] = false;
        }
        vsm_cb_cpu_valid_ = false;
        restir_lights_cpu_.clear();
        restir_light_count_ = 0;
        restir_lights_explicit_ = false;
        rt_tlas_has_masked_ = false;
        rt_direct_rs_.Reset();
        rt_soft_sun_pso_.Reset(); rt_soft_sun_denoise_pso_.Reset();
        rt_restir_di_temp_pso_.Reset(); rt_restir_di_spatial_pso_.Reset();
        rt_restir_di_denoise_pso_.Reset(); rt_direct_resolve_pso_.Reset();
        rt_direct_pipelines_attempted_ = false;
        rt_sun_raw_.Reset(); rt_sun_denoise_[0].Reset(); rt_sun_denoise_[1].Reset();
        rt_restir_di_res_[0].Reset(); rt_restir_di_res_[1].Reset();
        rt_restir_di_raw_.Reset(); rt_restir_di_denoise_[0].Reset(); rt_restir_di_denoise_[1].Reset();
        hdr_resolve_tmp_.Reset();
        sun_direct_rt_.Reset();
        rt_sun_hist_valid_ = false; rt_sun_hist_idx_ = 0;
        rt_restir_di_hist_valid_ = false; rt_restir_di_hist_idx_ = 0;
        allocated_gpu_bytes_ = 0;

        fluid_dens_tex_.Reset(); fluid_dens_b_.Reset();
        fluid_vel_tex_.Reset(); fluid_vel_b_.Reset();
        fluid_div_tex_.Reset();
        fluid_pres_tex_.Reset(); fluid_pres_b_.Reset();
        sparse_brick_table_buf_.Reset(); sparse_brick_pool_buf_.Reset();
        sparse_probes_buf_.Reset(); sparse_hash_buf_.Reset(); sparse_probe_idx_buf_.Reset();
        sparse_gi_uav_tex_.Reset(); sparse_gi_ping_tex_.Reset();
        global_sdf_tex_.Reset(); vt_page_table_tex_.Reset(); vt_phys_atlas_tex_.Reset();
        gpu_particles_buf_.Reset(); gpu_particle_count_ = 0;
        clustered_lights_buf_.Reset(); cluster_grid_buf_.Reset(); cluster_indices_buf_.Reset();
        vsm_page_table_tex_.Reset(); vsm_physical_atlas_.Reset();
        vsm_page_req_buf_.Reset(); vsm_zero_req_buf_.Reset();
        vsm_last_written_slot_ = UINT_MAX;
        vsm_phys_rendered_.fill(0u);
        vsm_has_unrendered_ = false;
        vsm_caster_cache_.clear();
        pending_default_uploads_.clear();
        pending_upload_bytes_.clear();
        prev_cam_stationary_ = false;
        vsm_caster_baseline_valid_ = false;
        rt_raw_tex_.Reset(); rt_restir_hist_[0].Reset(); rt_restir_hist_[1].Reset(); rt_restir_spatial_tex_.Reset();
        rt_svgf_hist_[0].Reset(); rt_svgf_hist_[1].Reset();
        rt_svgf_moments_[0].Reset(); rt_svgf_moments_[1].Reset(); rt_svgf_ping_tex_.Reset();
        rt_refl_ao_raw_.Reset(); rt_refl_ao_hist_[0].Reset(); rt_refl_ao_hist_[1].Reset();
        rt_prev_depth_.Reset(); rt_prev_normal_.Reset();
        rt_temporal_valid_ = false; rt_restir_valid_ = false; rt_refl_ao_valid_ = false; rt_prev_gbuf_valid_ = false;
        rt_restir_idx_ = 0; rt_svgf_idx_ = 0; rt_refl_ao_idx_ = 0;
        visbuf_sw_depth_.Reset(); visbuf_sw_vis_.Reset(); visbuf_tiles_.Reset();
        visbuf_stats_buf_.Reset();
        vb_zero_stats_buf_.Reset();
        vb_indirect_args_buf_.Reset();
        vb_init_indirect_buf_.Reset();
        for (int i = 0; i < 2; ++i) {
            if (visbuf_stats_rb_[i] && visbuf_stats_mapped_[i]) {
                visbuf_stats_rb_[i]->Unmap(0, nullptr);
            }
            visbuf_stats_rb_[i].Reset();
            visbuf_stats_mapped_[i] = nullptr;
            visbuf_stats_fence_[i] = 0;
            visbuf_stats_pending_[i] = false;
        }
        vb_tasks_buf_.Reset(); vb_tasks_cap_ = 0;
        vb_pool_verts_.Reset(); vb_pool_verts_cap_ = 0; vb_pool_verts_count_ = 0;
        vb_pool_meshlets_.Reset(); vb_pool_meshlets_cap_ = 0; vb_pool_meshlets_count_ = 0;
        vb_pool_mverts_.Reset(); vb_pool_mverts_cap_ = 0; vb_pool_mverts_count_ = 0;
        vb_pool_mtris_.Reset(); vb_pool_mtris_cap_ = 0; vb_pool_mtris_count_ = 0;
        vb_pool_compactions_ = 0u;
        vb_pool_stale_erases_ = 0u;
        vb_frame_seq_ = 0u;
        vb_mesh_pool_allocs_.clear();
        vb_draw_list_scratch_.clear();
        if (async_compute_queue_ && async_compute_fence_) {
            const uint64_t done_v = ++async_compute_fence_val_;
            if (SUCCEEDED(async_compute_queue_->Signal(async_compute_fence_.Get(), done_v)) &&
                async_compute_fence_->GetCompletedValue() < done_v && fence_event_) {
                async_compute_fence_->SetEventOnCompletion(done_v, fence_event_);
                WaitForSingleObject(fence_event_, 5000);
            }
        }
        async_compute_fence_.Reset();
        async_compute_cmd_list_.Reset();
        async_compute_queue_.Reset();
        async_compute_fence_val_ = 0u;
        if (gpu_scene_upload_ring_ && gpu_scene_ring_mapped_) gpu_scene_upload_ring_->Unmap(0, nullptr);
        gpu_scene_upload_ring_.Reset(); gpu_scene_ring_mapped_ = nullptr;
        gpu_scene_ring_size_ = 0; gpu_scene_ring_head_ = 0;
        gpu_scene_buf_.Reset(); gpu_scene_capacity_ = 0;
        gpu_scene_srv_index_ = UINT_MAX;
        vb_srv_tasks_ = vb_srv_meshlets_ = vb_srv_mverts_ = vb_srv_mtris_ = vb_srv_verts_ = UINT_MAX;
        last_gpu_scene_stats_ = {};
        visbuf_dispatch_cmd_sig_.Reset();
        visbuf_build_tasks_pso_.Reset(); visbuf_build_tasks_rs_.Reset();
        visbuf_sw_raster_sm66_pso_.Reset(); visbuf_raster_sm66_rs_.Reset();
        visbuf_shade_sm66_pso_.Reset(); visbuf_shade_sm66_rs_.Reset();
        ibl_cb_.Reset();
        sparse_sdf_cb_.Reset();
        ae_hist_buf_.Reset(); ae_state_buf_.Reset();
        frame_count_ = 0;
        frame_slot_idx_ = 0u;
        submitted_frame_seq_ = 0u;
        completed_gpu_frames_.clear();
        brdf_lut_baked_ = false;
        sky_ibl_valid_ = false;
        sky_atmo_static_luts_baked_ = false;
        sky_aerial_lut_valid_ = false;
        sky_atmo_srv_base_ = 0u;
        sky_atmo_uav_base_ = 0u;
        probe_sh_uav_base_ = 0u;
        probe_sh_tex_dims_[0] = probe_sh_tex_dims_[1] = probe_sh_tex_dims_[2] = 0;
        scene_color_copy_srv_ = 0u;
        scene_depth_copy_srv_ = 0u;
        taa_history_valid_ = false;
        taa_hist_idx_ = 0;
        last_use_hdr_post_ = false;
        last_ibl_sun_valid_ = false;
        for (int i = 0; i < 4; ++i) { pt_shadow_valid_[i] = false; pt_shadow_slot_sig_[i] = 0u; }
        for (int i = 0; i < 3; ++i) { csm_valid_[i] = false; csm_cache_sig_[i] = 0u; csm_small_cache_sig_[i] = 0u; }
        dedup_caster_keys_.clear();
        dedup_small_keys_.clear();
        vsm_reqs_.clear();
        vsm_req_unrendered_.clear();
        vsm_other_unrendered_.clear();
        vsm_upload_pt_.clear();
        visbuf_pipelines_attempted_ = false;
        cloth_hair_pipelines_attempted_ = false;
        ocean_pipelines_attempted_ = false;
        fluid_pipelines_attempted_ = false;
        sparse_gi_pipelines_attempted_ = false;
        sdf_gi_pipelines_attempted_ = false;
        particle_pipelines_attempted_ = false;
        contact_sheet_pipeline_attempted_ = false;
        decal_pipeline_attempted_ = false;
        substrate_wpo_pipelines_attempted_ = false;
        aux_mrt_pipelines_attempted_ = false;
        meshlet_pipelines_attempted_ = false;
        clouds_pipeline_attempted_ = false;
        indirect_cull_pipeline_attempted_ = false;
        ldr_fallback_pipelines_attempted_ = false;
        point_shadow_pipelines_attempted_ = false;
        froxel_pipelines_attempted_ = false;
        vsm_mark_pipeline_attempted_ = false;
        rt_basic_pipeline_attempted_ = false;
        white_tex_.Reset(); flat_normal_tex_.Reset(); font_tex_.Reset(); default_depth_tex_.Reset();
        default_r32u_tex_.Reset(); default_r32u_srv_index_ = 0u;
        zero_rgba8_tex_.Reset(); zero_hdr_tex_.Reset(); default_3d_tex_.Reset();
        shadow_arr_tex_.Reset(); point_shadow_cube_tex_.Reset();
        point_shadow_allocated_512_ = false;
        active_recording_slot_ = UINT_MAX;
        brdf_lut_tex_.Reset(); sky_ibl_cube_tex_.Reset(); sky_ibl_src_cube_.Reset();
        sky_trans_lut_tex_.Reset(); sky_ms_lut_tex_.Reset(); sky_aerial_lut_tex_.Reset();
        scene_color_copy_.Reset(); scene_depth_copy_.Reset();
        froxel_scatter_tex_.Reset(); froxel_accum_tex_.Reset(); hiz_tex_.Reset();
        for (int i = 0; i < 4; ++i) probe_sh_tex_[i].Reset();
        hdr_color_.Reset(); hdr_post_.Reset(); gtao_raw_.Reset(); gtao_blur_.Reset();
        bloom_m0_.Reset(); bloom_m1_.Reset(); bloom_m2_.Reset(); taa_hist_[0].Reset(); taa_hist_[1].Reset();
        normal_rough_.Reset(); albedo_metal_rt_.Reset(); velocity_rt_.Reset(); actor_pick_rt_.Reset();
        offscreen_color_.Reset(); offscreen_depth_.Reset();
        readback_buf_.Reset(); velocity_rb_.Reset(); pick_rb_.Reset();
        contact_sheet_tex_.Reset(); contact_sheet_rb_.Reset();
        ts_query_heap_.Reset(); ts_readback_buf_.Reset();
        swapchain_.Reset();

        post_root_sig_.Reset(); sky_ibl_rs_.Reset(); sky_atmo_rs_.Reset(); auto_exp_rs_.Reset(); hiz_rs_.Reset(); froxel_rs_.Reset();
        sky_trans_pso_.Reset(); sky_ms_pso_.Reset(); sky_aerial_pso_.Reset();
        rt_rs_.Reset(); rt_svgf_rs_.Reset(); vsm_mark_rs_.Reset(); clustered_cull_rs_.Reset();
        meshlet_cull_rs_.Reset(); meshlet_hw_rs_.Reset(); sparse_gi_rs_.Reset(); fluid_rs_.Reset();
        sdf_gi_rs_.Reset(); particle_billboard_rs_.Reset();
        brdf_lut_rs_.Reset();
        brdf_lut_pso_.Reset(); sky_bake_pso_.Reset(); sky_prefilter_pso_.Reset();
        ae_hist_pso_.Reset(); ae_adapt_pso_.Reset(); hiz_mip0_pso_.Reset(); hiz_down_pso_.Reset();
        froxel_inject_pso_.Reset(); froxel_integrate_pso_.Reset();
        rt_basic_pso_.Reset(); rt_multibounce_pso_.Reset(); rt_refl_ao_pso_.Reset(); rt_refl_ao_denoise_pso_.Reset();
        rt_copy_gbuffer_history_pso_.Reset();
        rt_restir_temporal_pso_.Reset(); rt_restir_spatial_pso_.Reset();
        rt_svgf_temporal_pso_.Reset(); rt_svgf_atrous_pso_.Reset();
        vsm_mark_pso_.Reset(); clustered_cull_pso_.Reset(); meshlet_cull_pso_.Reset(); meshlet_hw_pso_.Reset();
        clouds_3d_pso_.Reset(); fluid_comp_pso_.Reset(); sdf_gi_pso_.Reset(); particle_billboard_pso_.Reset();
        pbr_wpo_mrt_pso_.Reset(); pbr_substrate_mrt_pso_.Reset();
        sky_mrt_pso_.Reset(); pbr_mrt_opaque_pso_.Reset(); pbr_mrt_masked_pso_.Reset(); pbr_mrt_instanced_pso_.Reset(); pbr_mrt_instanced_masked_pso_.Reset(); pbr_mrt_translucent_pso_.Reset();
        gtao_pso_.Reset(); gtao_blur_pso_.Reset(); viogi_pso_.Reset();
        bloom_thresh_pso_.Reset(); bloom_down_pso_.Reset(); bloom_up_pso_.Reset(); taa_tonemap_pso_.Reset();
        skin_pso_.Reset(); sky_pso_.Reset(); shadow_pso_.Reset(); decal_pso_.Reset();
        shadow_masked_pso_.Reset(); point_shadow_pso_.Reset(); point_shadow_masked_pso_.Reset(); aux_mrt_pso_.Reset(); aux_mrt_skin_pso_.Reset();
        pbr_opaque_pso_.Reset(); pbr_instanced_pso_.Reset(); pbr_translucent_pso_.Reset();
        hud_pso_.Reset();
        indirect_cull_pso_.Reset();
        particle_sim_pso_.Reset();
        visbuf_clear_pso_.Reset(); visbuf_sw_raster_pso_.Reset();
        visbuf_classify_pso_.Reset(); visbuf_shade_pso_.Reset();
        cloth_predict_pso_.Reset(); cloth_solve_pso_.Reset(); cloth_apply_pso_.Reset();
        hair_sim_pso_.Reset();
        ocean_wave_pso_.Reset(); ocean_fft_spec_pso_.Reset(); ocean_fft_pass_pso_.Reset(); ocean_fft_final_pso_.Reset();
        fluid_inject_pso_.Reset(); fluid_advect_pso_.Reset(); fluid_div_pso_.Reset();
        fluid_jacobi_pso_.Reset(); fluid_project_pso_.Reset();
        sparse_gi_pso_.Reset(); sparse_atrous_pso_.Reset();
        contact_sheet_pso_.Reset();
        brdf_lut_pso_.Reset();

        gfx_root_sig_.Reset();
        compute_skin_rs_.Reset();
        indirect_cull_rs_.Reset();
        particle_sim_rs_.Reset();
        visbuf_clear_rs_.Reset(); visbuf_raster_rs_.Reset(); visbuf_classify_rs_.Reset(); visbuf_shade_rs_.Reset();
        cloth_rs_.Reset(); hair_rs_.Reset();
        ocean_wave_rs_.Reset(); ocean_fft_rs_.Reset();
        contact_sheet_rs_.Reset();
        brdf_lut_rs_.Reset();

        srv_heap_.Reset(); dsv_heap_.Reset(); rtv_heap_.Reset();
        SavePsoLibraryToDisk();
        pso_library_.Reset();
        pso_lib_backing_.clear();
        pso_lib_dirty_ = false;
        cmd_list_.Reset(); cmd_alloc_.Reset(); queue_.Reset();
        fence_.Reset();
        if (fence_event_) { CloseHandle(fence_event_); fence_event_ = nullptr; }
        HarvestValidationErrors();
        if (debug_layer_enabled_ && device_) {
            ComPtr<ID3D12DebugDevice> debug_dev;
            if (SUCCEEDED(device_.As(&debug_dev)) && debug_dev) {
                debug_dev->ReportLiveDeviceObjects(D3D12_RLDO_SUMMARY | D3D12_RLDO_DETAIL | D3D12_RLDO_IGNORE_INTERNAL);
            }
            HarvestValidationErrors();
        }
        info_queue_.Reset();
        dxc_.Shutdown();
        device_.Reset();
#ifdef __ID3D12SDKConfiguration1_INTERFACE_DEFINED__
        device_factory_.Reset();
#endif
        initialized_ = false;
    }

    // ---- Shader Cache & Live Reload ----
    void SetShaderCachePath(const std::string& path) override {
        shader_cache_path_ = path;
    }
    bool FlushShaderCache() override {
        if (shader_cache_path_.empty()) return false;
        std::error_code ec;
        std::filesystem::create_directories(shader_cache_path_, ec);
        if (ec) return false;
        SavePsoLibraryToDisk();
        return true;
    }
    bool WasLastShaderCacheHit() const override { return last_shader_cache_hit_; }
    bool ReloadShaders() override {
        if (!initialized_) return false;
        WaitForGpu();
        hlsl_source_ = ReadTextFile(GetDX12ShaderSourcePath());
        dxil_mem_cache_.clear();
        custom_material_psos_.clear();
        custom_material_mrt_psos_.clear();
        visbuf_pipelines_attempted_ = false;
        cloth_hair_pipelines_attempted_ = false;
        ocean_pipelines_attempted_ = false;
        fluid_pipelines_attempted_ = false;
        sparse_gi_pipelines_attempted_ = false;
        sdf_gi_pipelines_attempted_ = false;
        particle_pipelines_attempted_ = false;
        contact_sheet_pipeline_attempted_ = false;
        decal_pipeline_attempted_ = false;
        substrate_wpo_pipelines_attempted_ = false;
        aux_mrt_pipelines_attempted_ = false;
        meshlet_pipelines_attempted_ = false;
        clouds_pipeline_attempted_ = false;
        indirect_cull_pipeline_attempted_ = false;
        rt_direct_pipelines_attempted_ = false;
        ldr_fallback_pipelines_attempted_ = false;
        point_shadow_pipelines_attempted_ = false;
        froxel_pipelines_attempted_ = false;
        vsm_mark_pipeline_attempted_ = false;
        rt_basic_pipeline_attempted_ = false;
        // Reset lazy PSOs so they recompile on next use
        decal_pso_.Reset(); aux_mrt_pso_.Reset(); aux_mrt_skin_pso_.Reset();
        sky_pso_.Reset(); pbr_opaque_pso_.Reset(); pbr_instanced_pso_.Reset(); pbr_translucent_pso_.Reset();
        point_shadow_pso_.Reset(); point_shadow_masked_pso_.Reset();
        froxel_inject_pso_.Reset(); froxel_integrate_pso_.Reset();
        vsm_mark_pso_.Reset(); rt_basic_pso_.Reset(); rt_copy_gbuffer_history_pso_.Reset();
        pbr_wpo_mrt_pso_.Reset(); pbr_substrate_mrt_pso_.Reset();
        clouds_3d_pso_.Reset(); fluid_comp_pso_.Reset();
        fluid_inject_pso_.Reset(); fluid_advect_pso_.Reset(); fluid_div_pso_.Reset();
        fluid_jacobi_pso_.Reset(); fluid_project_pso_.Reset();
        sparse_gi_pso_.Reset(); sparse_atrous_pso_.Reset(); sdf_gi_pso_.Reset();
        particle_sim_pso_.Reset(); particle_billboard_pso_.Reset();
        contact_sheet_pso_.Reset(); indirect_cull_pso_.Reset();
        meshlet_cull_pso_.Reset(); meshlet_hw_pso_.Reset();
        cloth_predict_pso_.Reset(); cloth_solve_pso_.Reset(); cloth_apply_pso_.Reset(); hair_sim_pso_.Reset();
        ocean_wave_pso_.Reset(); ocean_fft_spec_pso_.Reset(); ocean_fft_pass_pso_.Reset(); ocean_fft_final_pso_.Reset();
        visbuf_clear_pso_.Reset(); visbuf_sw_raster_pso_.Reset(); visbuf_classify_pso_.Reset(); visbuf_shade_pso_.Reset();
        visbuf_build_tasks_pso_.Reset(); visbuf_sw_raster_sm66_pso_.Reset(); visbuf_shade_sm66_pso_.Reset();
        rt_soft_sun_pso_.Reset(); rt_soft_sun_denoise_pso_.Reset();
        rt_restir_di_temp_pso_.Reset(); rt_restir_di_spatial_pso_.Reset();
        rt_restir_di_denoise_pso_.Reset(); rt_direct_resolve_pso_.Reset();
        return CreatePipelines();
    }
    double LastFrameGpuMs() const override {
        auto* self = const_cast<DX12RHIDevice*>(this);
        self->HarvestCompletedTimestampsNonBlocking();
        if (last_frame_gpu_ms_ <= 0.0 && self->HasPendingTimestampSlots()) {
            self->WaitForGpu();
        }
        return last_frame_gpu_ms_;
    }
    uint64_t SubmittedFrameSequence() const override { return submitted_frame_seq_; }
    bool CollectCompletedGpuFrameTimes(uint64_t first_seq_inclusive,
                                       uint64_t last_seq_inclusive,
                                       std::vector<double>& out_gpu_ms) override {
        out_gpu_ms.clear();
        if (!initialized_ || last_seq_inclusive < first_seq_inclusive) return false;
        WaitForGpu();
        for (const auto& [seq, ms] : completed_gpu_frames_) {
            if (seq >= first_seq_inclusive && seq <= last_seq_inclusive) {
                out_gpu_ms.push_back(ms);
            }
        }
        return !out_gpu_ms.empty();
    }
    void WaitForGpuPassTimings() override {
        WaitForGpu();
    }

    // ---- Temporal Upscaler ----
    bool SupportsTemporalUpscaler() const override { return false; }
    void SetRenderScale(float scale) override { render_scale_ = std::clamp(scale, 0.5f, 1.0f); }
    float GetRenderScale() const override { return render_scale_; }

    // ---- Textures (Batched GPU Uploads #146 + Hardware sRGB #145 + BC1/BC3/BC4/BC5/BC7 + GPU TrimTextureTopMips) ----
    bool UploadTextureRGBA8Ex(const Uuid7& texture_id, int width, int height, const uint8_t* rgba8, bool is_srgb) override {
        if (!initialized_ || !rgba8 || width <= 0 || height <= 0) return false;
        const DXGI_FORMAT fmt = is_srgb ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM;
        uint32_t existing_srv = UINT_MAX;
        auto existing_it = texture_cache_.find(texture_id);
        if (existing_it != texture_cache_.end()) existing_srv = existing_it->second.srv_index;
        if (existing_srv == UINT_MAX && next_srv_index_ >= kSrvHeapCapacity) return false;

        // Generate full box-filtered mip chain (in linear light when is_srgb for physically accurate specular/albedo mips, #145)
        std::vector<std::pair<int, int>> dims;
        int mw = width, mh = height;
        while (true) {
            dims.push_back({mw, mh});
            if (mw == 1 && mh == 1) break;
            mw = std::max(1, mw >> 1);
            mh = std::max(1, mh >> 1);
        }
        const uint32_t mip_cnt = static_cast<uint32_t>(dims.size());
        std::vector<std::vector<uint8_t>> mip_data(mip_cnt);
        mip_data[0].assign(rgba8, rgba8 + static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
        for (uint32_t m = 1u; m < mip_cnt; ++m) {
            const int pw = dims[m - 1u].first, ph = dims[m - 1u].second;
            const int cw = dims[m].first, ch = dims[m].second;
            mip_data[m].resize(static_cast<size_t>(cw) * static_cast<size_t>(ch) * 4u);
            const uint8_t* prev = mip_data[m - 1u].data();
            uint8_t* dst = mip_data[m].data();
            for (int y = 0; y < ch; ++y) {
                const int sy0 = std::min(y * 2, ph - 1), sy1 = std::min(y * 2 + 1, ph - 1);
                for (int x = 0; x < cw; ++x) {
                    const int sx0 = std::min(x * 2, pw - 1), sx1 = std::min(x * 2 + 1, pw - 1);
                    const uint8_t* p00 = prev + (static_cast<size_t>(sy0) * pw + sx0) * 4u;
                    const uint8_t* p10 = prev + (static_cast<size_t>(sy0) * pw + sx1) * 4u;
                    const uint8_t* p01 = prev + (static_cast<size_t>(sy1) * pw + sx0) * 4u;
                    const uint8_t* p11 = prev + (static_cast<size_t>(sy1) * pw + sx1) * 4u;
                    uint8_t* outp = dst + (static_cast<size_t>(y) * cw + x) * 4u;
                    if (is_srgb) {
                        for (int c = 0; c < 3; ++c) {
                            const float lin = 0.25f * (SrgbByteToLinearDX12(p00[c]) + SrgbByteToLinearDX12(p10[c]) +
                                                       SrgbByteToLinearDX12(p01[c]) + SrgbByteToLinearDX12(p11[c]));
                            outp[c] = LinearToSrgbByteDX12(lin);
                        }
                        outp[3] = static_cast<uint8_t>((uint32_t(p00[3]) + p10[3] + p01[3] + p11[3] + 2u) >> 2u);
                    } else {
                        for (int c = 0; c < 4; ++c) {
                            outp[c] = static_cast<uint8_t>((uint32_t(p00[c]) + p10[c] + p01[c] + p11[c] + 2u) >> 2u);
                        }
                    }
                }
            }
        }

        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC tdesc{};
        tdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        tdesc.Width = static_cast<UINT64>(width);
        tdesc.Height = static_cast<UINT>(height);
        tdesc.DepthOrArraySize = 1;
        tdesc.MipLevels = static_cast<UINT16>(mip_cnt);
        tdesc.Format = fmt;
        tdesc.SampleDesc.Count = 1;

        ComPtr<ID3D12Resource> tex;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &tdesc,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tex)))) return false;

        std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps(mip_cnt);
        std::vector<UINT> num_rows(mip_cnt);
        std::vector<UINT64> row_bytes(mip_cnt);
        UINT64 total_staging = 0;
        device_->GetCopyableFootprints(&tdesc, 0, mip_cnt, 0, fps.data(), num_rows.data(), row_bytes.data(), &total_staging);

        constexpr UINT64 kMaxBatchTexStagingBytes = 32ull * 1024ull * 1024ull;
        if ((!pending_tex_uploads_.empty() || !pending_default_uploads_.empty()) &&
            (pending_tex_staging_bytes_ + static_cast<UINT64>(pending_upload_bytes_.size()) + total_staging > kMaxBatchTexStagingBytes)) {
            FlushPendingDefaultUploads();
        }
        if (existing_srv != UINT_MAX) {
            FlushPendingDefaultUploads();
            WaitForGpu();
        }

        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto up_rd = MakeBufferDesc(total_staging);
        ComPtr<ID3D12Resource> staging;
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &up_rd,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&staging)))) return false;
        uint8_t* mapped = nullptr;
        staging->Map(0, nullptr, reinterpret_cast<void**>(&mapped));
        uint64_t payload_bytes = 0u;
        for (uint32_t m = 0u; m < mip_cnt; ++m) {
            const size_t src_row = static_cast<size_t>(dims[m].first) * 4u;
            const size_t copy_row = std::min(src_row, static_cast<size_t>(row_bytes[m]));
            for (UINT r = 0; r < num_rows[m]; ++r) {
                std::memcpy(mapped + fps[m].Offset + static_cast<size_t>(r) * fps[m].Footprint.RowPitch,
                            mip_data[m].data() + static_cast<size_t>(r) * src_row, copy_row);
            }
            payload_bytes += mip_data[m].size();
        }
        staging->Unmap(0, nullptr);

        // Issue #146: Batch texture copy into FlushPendingDefaultUploads() instead of per-texture WaitForGpu()!
        pending_tex_uploads_.push_back(PendingTexUploadDX12{tex, std::move(staging), std::move(fps)});
        pending_tex_staging_bytes_ += total_staging;
        if (pending_tex_staging_bytes_ + static_cast<UINT64>(pending_upload_bytes_.size()) >= kMaxBatchTexStagingBytes) {
            FlushPendingDefaultUploads();
        }

        const uint32_t srv_slot = (existing_srv != UINT_MAX) ? existing_srv : next_srv_index_++;
        D3D12_SHADER_RESOURCE_VIEW_DESC srvd{};
        srvd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvd.Format = fmt;
        srvd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvd.Texture2D.MipLevels = mip_cnt;
        D3D12_CPU_DESCRIPTOR_HANDLE cpu_h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        cpu_h.ptr += static_cast<SIZE_T>(srv_slot) * srv_step_;
        device_->CreateShaderResourceView(tex.Get(), &srvd, cpu_h);

        if (existing_it != texture_cache_.end()) allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, existing_it->second.gpu_bytes);
        texture_cache_[texture_id] = CachedDX12Texture{std::move(tex), srv_slot, payload_bytes, width, height, mip_cnt, fmt, is_srgb};
        allocated_gpu_bytes_ += payload_bytes;
        return true;
    }

    bool UploadTextureRGBA8(const Uuid7& texture_id, int width, int height, const uint8_t* rgba8) override {
        return UploadTextureRGBA8Ex(texture_id, width, height, rgba8, false);
    }

    bool UploadTextureCompressedEx(const Uuid7& texture_id, ECompressedTexFormat fmt,
                                   int width, int height, const std::vector<CompressedMipLevel>& mips,
                                   bool is_srgb) override {
        if (!initialized_ || !texture_id.IsValid() || width <= 0 || height <= 0 || mips.empty()) return false;
        DXGI_FORMAT dxgi_fmt = MapCompressedFormatToDXGI(fmt, is_srgb);
        if (dxgi_fmt == DXGI_FORMAT_UNKNOWN) return false;
        auto existing_it = texture_cache_.find(texture_id);
        if (existing_it == texture_cache_.end() && next_srv_index_ >= kSrvHeapCapacity) return false;

        int bw = 4, bh = 4;
        size_t block_bytes = 8;
        if (!GetCompressedFormatBlockInfo(fmt, bw, bh, block_bytes)) return false;

        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC tdesc{};
        tdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        tdesc.Width = static_cast<UINT64>(width);
        tdesc.Height = static_cast<UINT>(height);
        tdesc.DepthOrArraySize = 1;
        tdesc.MipLevels = static_cast<UINT16>(mips.size());
        tdesc.Format = dxgi_fmt;
        tdesc.SampleDesc.Count = 1;

        ComPtr<ID3D12Resource> tex;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &tdesc,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tex)))) {
            return false;
        }

        std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps(mips.size());
        std::vector<UINT> num_rows(mips.size());
        std::vector<UINT64> row_bytes(mips.size());
        UINT64 total_bytes = 0;
        device_->GetCopyableFootprints(&tdesc, 0, static_cast<UINT>(mips.size()), 0,
                                       fps.data(), num_rows.data(), row_bytes.data(), &total_bytes);

        constexpr UINT64 kMaxBatchTexStagingBytes = 32ull * 1024ull * 1024ull;
        if ((!pending_tex_uploads_.empty() || !pending_default_uploads_.empty()) &&
            (pending_tex_staging_bytes_ + static_cast<UINT64>(pending_upload_bytes_.size()) + total_bytes > kMaxBatchTexStagingBytes)) {
            FlushPendingDefaultUploads();
        }
        if (existing_it != texture_cache_.end()) {
            FlushPendingDefaultUploads();
            WaitForGpu();
        }

        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto up_rd = MakeBufferDesc(total_bytes);
        ComPtr<ID3D12Resource> staging;
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &up_rd,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&staging)))) {
            return false;
        }

        uint8_t* mapped = nullptr;
        staging->Map(0, nullptr, reinterpret_cast<void**>(&mapped));
        for (size_t m = 0; m < mips.size(); ++m) {
            const auto& ml = mips[m];
            const size_t expected_row = static_cast<size_t>((ml.width + bw - 1) / bw) * block_bytes;
            const size_t copy_row = std::min(expected_row, static_cast<size_t>(row_bytes[m]));
            for (UINT r = 0; r < num_rows[m]; ++r) {
                const size_t src_off = static_cast<size_t>(r) * expected_row;
                if (src_off + copy_row > ml.data.size()) break;
                std::memcpy(mapped + fps[m].Offset + static_cast<size_t>(r) * fps[m].Footprint.RowPitch,
                            ml.data.data() + src_off, copy_row);
            }
        }
        staging->Unmap(0, nullptr);

        // Issue #146: Batch compressed texture copy into FlushPendingDefaultUploads() (zero per-texture GPU stall!)
        pending_tex_uploads_.push_back(PendingTexUploadDX12{tex, std::move(staging), std::move(fps)});
        pending_tex_staging_bytes_ += total_bytes;
        if (pending_tex_staging_bytes_ + static_cast<UINT64>(pending_upload_bytes_.size()) >= kMaxBatchTexStagingBytes) {
            FlushPendingDefaultUploads();
        }

        uint32_t srv_slot = (existing_it != texture_cache_.end()) ? existing_it->second.srv_index : next_srv_index_++;
        D3D12_SHADER_RESOURCE_VIEW_DESC srvd{};
        srvd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvd.Format = dxgi_fmt;
        srvd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvd.Texture2D.MipLevels = static_cast<UINT>(mips.size());
        D3D12_CPU_DESCRIPTOR_HANDLE cpu_h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        cpu_h.ptr += static_cast<SIZE_T>(srv_slot) * srv_step_;
        device_->CreateShaderResourceView(tex.Get(), &srvd, cpu_h);

        uint64_t payload_bytes = 0;
        for (const auto& ml : mips) payload_bytes += static_cast<uint64_t>(ml.data.size());
        if (existing_it != texture_cache_.end()) allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, existing_it->second.gpu_bytes);
        const bool hw_srgb = (dxgi_fmt == DXGI_FORMAT_BC1_UNORM_SRGB || dxgi_fmt == DXGI_FORMAT_BC2_UNORM_SRGB ||
                              dxgi_fmt == DXGI_FORMAT_BC3_UNORM_SRGB || dxgi_fmt == DXGI_FORMAT_BC7_UNORM_SRGB ||
                              dxgi_fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
        texture_cache_[texture_id] = CachedDX12Texture{std::move(tex), srv_slot, payload_bytes, width, height,
                                                       static_cast<uint32_t>(mips.size()), dxgi_fmt, hw_srgb};
        allocated_gpu_bytes_ += payload_bytes;
        return true;
    }

    bool UploadTextureCompressed(const Uuid7& texture_id, ECompressedTexFormat fmt,
                                 int width, int height, const std::vector<CompressedMipLevel>& mips) override {
        return UploadTextureCompressedEx(texture_id, fmt, width, height, mips, false);
    }

    void ReleaseTexture(const Uuid7& texture_id) override {
        auto it = texture_cache_.find(texture_id);
        if (it != texture_cache_.end()) {
            FlushPendingDefaultUploads();
            WaitForGpu();
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, it->second.gpu_bytes);
            texture_cache_.erase(it);
        }
    }

    uint32_t GetTextureResidentMipCount(const Uuid7& texture_id) const override {
        auto it = texture_cache_.find(texture_id);
        return (it != texture_cache_.end()) ? it->second.mip_levels : 0u;
    }

    bool TrimTextureTopMips(const Uuid7& texture_id, uint32_t drop_mip_levels,
                            uint64_t* out_new_gpu_bytes = nullptr) override {
        if (!initialized_ || !device_ || !cmd_alloc_ || !cmd_list_ || !queue_ || !srv_heap_ ||
            !texture_id.IsValid() || drop_mip_levels == 0u) return false;
        FlushPendingDefaultUploads();
        WaitForGpu();
        auto it = texture_cache_.find(texture_id);
        if (it == texture_cache_.end() || !it->second.tex || it->second.mip_levels <= 1u) return false;
        auto& entry = it->second;

        const bool is_bc = (entry.format == DXGI_FORMAT_BC1_UNORM || entry.format == DXGI_FORMAT_BC1_UNORM_SRGB ||
                            entry.format == DXGI_FORMAT_BC2_UNORM || entry.format == DXGI_FORMAT_BC2_UNORM_SRGB ||
                            entry.format == DXGI_FORMAT_BC3_UNORM || entry.format == DXGI_FORMAT_BC3_UNORM_SRGB ||
                            entry.format == DXGI_FORMAT_BC4_UNORM || entry.format == DXGI_FORMAT_BC5_UNORM ||
                            entry.format == DXGI_FORMAT_BC7_UNORM || entry.format == DXGI_FORMAT_BC7_UNORM_SRGB);
        const size_t block_bytes = (entry.format == DXGI_FORMAT_BC1_UNORM || entry.format == DXGI_FORMAT_BC1_UNORM_SRGB ||
                                    entry.format == DXGI_FORMAT_BC4_UNORM) ? 8u : 16u;

        uint32_t clamped_drop = 0u;
        const uint32_t max_cand = std::min<uint32_t>(drop_mip_levels, entry.mip_levels - 1u);
        for (uint32_t d = 1u; d <= max_cand; ++d) {
            const int nw = std::max(1, entry.w >> static_cast<int>(d));
            const int nh = std::max(1, entry.h >> static_cast<int>(d));
            if (nw < 16 && nh < 16) break;
            if (is_bc && ((nw % 4) != 0 || (nh % 4) != 0)) continue;
            clamped_drop = d;
        }
        if (clamped_drop == 0u) return false;

        const int new_w = std::max(1, entry.w >> static_cast<int>(clamped_drop));
        const int new_h = std::max(1, entry.h >> static_cast<int>(clamped_drop));
        const uint32_t new_mips = entry.mip_levels - clamped_drop;

        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC tdesc{};
        tdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        tdesc.Width = static_cast<UINT64>(new_w);
        tdesc.Height = static_cast<UINT>(new_h);
        tdesc.DepthOrArraySize = 1;
        tdesc.MipLevels = static_cast<UINT16>(new_mips);
        tdesc.Format = entry.format;
        tdesc.SampleDesc.Count = 1;

        ComPtr<ID3D12Resource> new_tex;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &tdesc,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&new_tex)))) {
            return false;
        }

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        auto oldToSrc = MakeTransition(entry.tex.Get(),
                                       D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                       D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd_list_->ResourceBarrier(1, &oldToSrc);
        for (uint32_t m = 0u; m < new_mips; ++m) {
            D3D12_TEXTURE_COPY_LOCATION src{entry.tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            src.SubresourceIndex = clamped_drop + m;
            D3D12_TEXTURE_COPY_LOCATION dst{new_tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            dst.SubresourceIndex = m;
            cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
        auto newToSrv = MakeTransition(new_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                                       D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cmd_list_->ResourceBarrier(1, &newToSrv);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        // Recreate bindless SRV at the EXACT SAME srv_index so existing draws/tables require zero rebuild
        D3D12_SHADER_RESOURCE_VIEW_DESC srvd{};
        srvd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvd.Format = entry.format;
        srvd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvd.Texture2D.MipLevels = new_mips;
        D3D12_CPU_DESCRIPTOR_HANDLE cpu_h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        cpu_h.ptr += static_cast<SIZE_T>(entry.srv_index) * srv_step_;
        device_->CreateShaderResourceView(new_tex.Get(), &srvd, cpu_h);

        uint64_t new_bytes = 0u;
        for (uint32_t m = 0u; m < new_mips; ++m) {
            const uint64_t mw = static_cast<uint64_t>(std::max(1, new_w >> static_cast<int>(m)));
            const uint64_t mh = static_cast<uint64_t>(std::max(1, new_h >> static_cast<int>(m)));
            if (is_bc) {
                new_bytes += ((mw + 3u) / 4u) * ((mh + 3u) / 4u) * block_bytes;
            } else {
                new_bytes += mw * mh * 4u;
            }
        }
        allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, entry.gpu_bytes);
        entry.tex = std::move(new_tex);
        entry.w = new_w;
        entry.h = new_h;
        entry.mip_levels = new_mips;
        entry.gpu_bytes = new_bytes;
        allocated_gpu_bytes_ += new_bytes;
        if (out_new_gpu_bytes) *out_new_gpu_bytes = new_bytes;
        return true;
    }

    bool SupportsAsyncCompute() const override {
        return initialized_ && async_compute_queue_ != nullptr && async_compute_fence_ != nullptr;
    }

    // ---- Meshes & Skinned Assets ----
    bool HasStaticMesh(const Uuid7& mesh_id, uint64_t revision) const override {
        auto it = mesh_cache_.find(mesh_id);
        return it != mesh_cache_.end() && it->second.vb && it->second.ib && it->second.revision == revision;
    }

    bool UploadStaticMesh(const Uuid7& mesh_id, const GpuVertex* vertices, uint32_t vertex_count,
                          const uint32_t* indices, uint32_t index_count, uint64_t revision) override {
        if (!initialized_ || !vertices || vertex_count == 0 || !indices || index_count == 0) return false;
        auto& cm = mesh_cache_[mesh_id];
        if (cm.vb && cm.ib && cm.vertex_count == vertex_count && cm.index_count == index_count && cm.revision == revision) {
            return true;
        }
        if (cm.vb || cm.ib) {
            WaitForGpu();
        }
        if (!cm.dedup_shared) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, cm.gpu_bytes);
        }
        FBox local_bb{};
        for (uint32_t vi = 0; vi < vertex_count; ++vi) {
            ExpandBoxPointDX12(local_bb, FVector(vertices[vi].pos[0], vertices[vi].pos[1], vertices[vi].pos[2]));
        }
        cm.local_bounds = local_bb;
        const UINT64 vbytes = sizeof(GpuVertex) * vertex_count;
        const bool use_u16 = (vertex_count <= 65535u);
        const uint32_t idx_stride = use_u16 ? 2u : 4u;
        const DXGI_FORMAT idx_fmt = use_u16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
        const UINT64 ibytes = (static_cast<UINT64>(idx_stride) * index_count + 3ull) & ~3ull;
        const std::string key = ComputeContentHashHex(vertices, static_cast<size_t>(vbytes),
                                                      indices, sizeof(uint32_t) * index_count);
        auto dit = static_mesh_dedup_.find(key);
        if (dit != static_mesh_dedup_.end() && dit->second.vb && dit->second.ib) {
            cm.vb = dit->second.vb;
            cm.ib = dit->second.ib;
            cm.vertex_count = vertex_count;
            cm.index_count = index_count;
            cm.revision = revision;
            cm.index_format = dit->second.index_format;
            cm.index_stride = dit->second.index_stride;
            cm.gpu_bytes = dit->second.vbytes + dit->second.ibytes;
            cm.owns_ib = false;
            cm.dedup_shared = true;
            if (cm.vb_srv_index != UINT_MAX || cm.ib_srv_index != UINT_MAX) RefreshMeshBindlessSrvs(cm);
            return true;
        }
        std::vector<uint16_t> idx16;
        const void* idx_src = indices;
        if (use_u16) {
            idx16.assign(static_cast<size_t>(ibytes / 2ull), 0u);
            for (uint32_t i = 0; i < index_count; ++i) idx16[i] = static_cast<uint16_t>(indices[i]);
            idx_src = idx16.data();
        }
        constexpr D3D12_RESOURCE_STATES kGeomDefaultState =
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER |
            D3D12_RESOURCE_STATE_INDEX_BUFFER |
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        const BufferUploadItemDX12 uploads[2] = {
            {vertices, vbytes, std::addressof(cm.vb), kGeomDefaultState},
            {idx_src,  ibytes, std::addressof(cm.ib), kGeomDefaultState},
        };
        if (!QueueDefaultBufferUpload(uploads, 2u)) return false;
        cm.vertex_count = vertex_count;
        cm.index_count = index_count;
        cm.revision = revision;
        cm.index_format = idx_fmt;
        cm.index_stride = idx_stride;
        cm.owns_ib = true;
        cm.dedup_shared = false;
        cm.gpu_bytes = vbytes + ibytes;
        allocated_gpu_bytes_ += cm.gpu_bytes;
        if (cm.vb_srv_index != UINT_MAX || cm.ib_srv_index != UINT_MAX) RefreshMeshBindlessSrvs(cm);
        static_mesh_dedup_[key] = {cm.vb, cm.ib, vbytes, ibytes, idx_fmt, idx_stride};
        return true;
    }

    bool HasSkinnedAsset(const Uuid7& asset_id) const override {
        auto it = skinned_assets_.find(asset_id);
        return it != skinned_assets_.end() && it->second.base_vb && it->second.ib;
    }

    bool UploadSkinnedAsset(const Uuid7& asset_id, const GpuSkinVertex* base_verts, uint32_t vertex_count,
                            const uint32_t* indices, uint32_t index_count) override {
        if (!initialized_ || !base_verts || vertex_count == 0 || !indices || index_count == 0) return false;
        if (skinned_assets_.find(asset_id) != skinned_assets_.end()) {
            WaitForGpu();
        }
        auto& sa = skinned_assets_[asset_id];
        if (!sa.dedup_shared) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, sa.gpu_bytes);
        }
        FBox local_bb{};
        for (uint32_t vi = 0; vi < vertex_count; ++vi) {
            ExpandBoxPointDX12(local_bb, FVector(base_verts[vi].pos[0], base_verts[vi].pos[1], base_verts[vi].pos[2]));
        }
        sa.local_bounds = local_bb;
        const bool use16 = (vertex_count <= 65535u);
        const DXGI_FORMAT idx_fmt = use16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
        const uint32_t idx_stride = use16 ? 2u : 4u;
        const UINT64 vbytes = sizeof(GpuSkinVertex) * vertex_count;
        const UINT64 ibytes = (static_cast<UINT64>(idx_stride) * index_count + 3ull) & ~3ull;
        std::vector<uint16_t> idx16;
        const void* idx_ptr = indices;
        if (use16) {
            idx16.assign(static_cast<size_t>(ibytes / 2ull), 0u);
            for (uint32_t i = 0; i < index_count; ++i) idx16[i] = static_cast<uint16_t>(indices[i]);
            idx_ptr = idx16.data();
        }
        const std::string key = ComputeContentHashHex(base_verts, static_cast<size_t>(vbytes),
                                                      idx_ptr, static_cast<size_t>(ibytes)) + (use16 ? "_i16" : "_i32");
        auto dit = skinned_asset_dedup_.find(key);
        if (dit != skinned_asset_dedup_.end() && dit->second.vb && dit->second.ib &&
            dit->second.index_format == idx_fmt && dit->second.index_stride == idx_stride) {
            sa.base_vb = dit->second.vb;
            sa.ib = dit->second.ib;
            sa.vertex_count = vertex_count;
            sa.index_count = index_count;
            sa.index_format = idx_fmt;
            sa.index_stride = idx_stride;
            sa.upload_revision++;
            sa.gpu_bytes = dit->second.vbytes + dit->second.ibytes;
            sa.dedup_shared = true;
            return true;
        }
        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto vrd = MakeBufferDesc(vbytes);
        auto ird = MakeBufferDesc(ibytes);
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &vrd,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&sa.base_vb)))) return false;
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &ird,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&sa.ib)))) return false;
        void* vp = nullptr;
        if (SUCCEEDED(sa.base_vb->Map(0, nullptr, &vp))) { std::memcpy(vp, base_verts, static_cast<size_t>(vbytes)); sa.base_vb->Unmap(0, nullptr); }
        void* ip = nullptr;
        if (SUCCEEDED(sa.ib->Map(0, nullptr, &ip))) { std::memcpy(ip, idx_ptr, static_cast<size_t>(ibytes)); sa.ib->Unmap(0, nullptr); }
        sa.vertex_count = vertex_count;
        sa.index_count = index_count;
        sa.index_format = idx_fmt;
        sa.index_stride = idx_stride;
        sa.upload_revision++;
        sa.gpu_bytes = vbytes + ibytes;
        sa.dedup_shared = false;
        allocated_gpu_bytes_ += sa.gpu_bytes;
        skinned_asset_dedup_[key] = {sa.base_vb, sa.ib, vbytes, ibytes, idx_fmt, idx_stride};
        return true;
    }

    void ReleaseMeshBuffer(const Uuid7& mesh_id) override {
        const bool has_any = (mesh_cache_.find(mesh_id) != mesh_cache_.end()) ||
                             (vb_mesh_pool_allocs_.find(mesh_id) != vb_mesh_pool_allocs_.end()) ||
                             (rt_blas_cache_.find(mesh_id) != rt_blas_cache_.end());
        if (has_any) {
            FlushPendingDefaultUploads();
            WaitForGpu();
        }
        auto it = mesh_cache_.find(mesh_id);
        if (it != mesh_cache_.end()) {
            if (!it->second.dedup_shared) {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, it->second.gpu_bytes);
            }
            mesh_cache_.erase(it);
        }
        if (vb_mesh_pool_allocs_.erase(mesh_id) > 0u) {
            vb_pool_stale_erases_++;
        }
        rt_blas_cache_.erase(mesh_id);
        rt_blas_updatable_.erase(mesh_id);
        for (auto sit = rt_submesh_blas_cache_.begin(); sit != rt_submesh_blas_cache_.end(); ) {
            if (sit->first.mesh_id == mesh_id) sit = rt_submesh_blas_cache_.erase(sit);
            else ++sit;
        }
        for (auto uit = rt_submesh_blas_updatable_.begin(); uit != rt_submesh_blas_updatable_.end(); ) {
            if (uit->first.mesh_id == mesh_id) uit = rt_submesh_blas_updatable_.erase(uit);
            else ++uit;
        }
    }

    uint64_t AllocatedGpuBytes() const override { return allocated_gpu_bytes_; }

    // ---- Compute Skinning & Morph ----
    bool ComputeSkinAndMorph(const GpuSkinVertex* in_verts, uint32_t vertex_count,
                             const GpuMat4* bone_matrices, uint32_t bone_count,
                             const GpuMorphDelta* morph_deltas, uint32_t morph_delta_count,
                             GpuVertex* out_verts) override {
        if (!initialized_ || !in_verts || !out_verts || vertex_count == 0) return false;

        std::vector<GpuMorphDelta> dense_deltas;
        if (morph_delta_count > 0 && morph_deltas) {
            uint32_t max_id = 0;
            for (uint32_t i = 0; i < morph_delta_count; ++i) {
                if (morph_deltas[i].source_vertex_id > max_id && morph_deltas[i].source_vertex_id < 4000000u)
                    max_id = morph_deltas[i].source_vertex_id;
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
        const uint32_t dense_count = static_cast<uint32_t>(dense_deltas.size());

        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);

        GpuMat4 identity{};
        identity.m[0] = identity.m[5] = identity.m[10] = identity.m[15] = 1.f;
        GpuMorphDelta dummy_delta{};

        auto makeUpload = [&](const void* data, UINT64 bytes, ComPtr<ID3D12Resource>& buf) -> bool {
            auto rd = MakeBufferDesc(bytes);
            if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&buf)))) return false;
            void* p = nullptr;
            if (FAILED(buf->Map(0, nullptr, &p))) return false;
            std::memcpy(p, data, static_cast<size_t>(bytes));
            buf->Unmap(0, nullptr);
            return true;
        };

        ComPtr<ID3D12Resource> inBuf, boneBuf, deltaBuf, outBuf, rbBuf;
        if (!makeUpload(in_verts, sizeof(GpuSkinVertex) * vertex_count, inBuf)) return false;
        if (!makeUpload((bone_count > 0 && bone_matrices) ? bone_matrices : &identity,
                        sizeof(GpuMat4) * std::max(1u, bone_count), boneBuf)) return false;
        if (!makeUpload(dense_count > 0 ? dense_deltas.data() : &dummy_delta,
                        sizeof(GpuMorphDelta) * std::max(1u, dense_count), deltaBuf)) return false;

        UINT64 out_bytes = sizeof(GpuVertex) * vertex_count;
        auto out_rd = MakeBufferDesc(out_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &out_rd,
                                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&outBuf)))) return false;
        auto rb_rd = MakeBufferDesc(out_bytes);
        if (FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_rd,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rbBuf)))) return false;

        SkinParamsCB params{vertex_count, bone_count, dense_count, 0};

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), skin_pso_.Get());
        cmd_list_->SetComputeRootSignature(compute_skin_rs_.Get());
        cmd_list_->SetComputeRoot32BitConstants(0, 4, &params, 0);
        cmd_list_->SetComputeRootShaderResourceView(1, inBuf->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootShaderResourceView(2, boneBuf->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootShaderResourceView(3, deltaBuf->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootUnorderedAccessView(4, outBuf->GetGPUVirtualAddress());
        cmd_list_->Dispatch((vertex_count + 255u) / 256u, 1, 1);

        auto toCopy = MakeTransition(outBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd_list_->ResourceBarrier(1, &toCopy);
        cmd_list_->CopyResource(rbBuf.Get(), outBuf.Get());
        cmd_list_->Close();

        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        void* mapped = nullptr;
        if (FAILED(rbBuf->Map(0, nullptr, &mapped))) return false;
        std::memcpy(out_verts, mapped, static_cast<size_t>(out_bytes));
        rbBuf->Unmap(0, nullptr);
        return true;
    }

    // ---- Frame Rendering ----
    bool RenderFrame(const GpuFrameConstants& frame,
                     const std::vector<RenderDrawItem>& draws,
                     const std::vector<GpuHudQuad>& hud_quads,
                     void* drawable_layer) override {
        static const std::vector<GpuSkinDispatchItem> kEmptySkin;
        static const std::vector<GpuDecalItem> kEmptyDecals;
        return RenderFrameAAA(frame, kEmptySkin, draws, kEmptyDecals, hud_quads, drawable_layer);
    }

    bool RenderFrameAAA(const GpuFrameConstants& frame,
                        const std::vector<GpuSkinDispatchItem>& skin_dispatches,
                        const std::vector<RenderDrawItem>& draws,
                        const std::vector<GpuDecalItem>& decals,
                        const std::vector<GpuHudQuad>& hud_quads,
                        void* drawable_layer) override {
        last_pass_timings_.clear();
        const bool ok = RenderFrameExImpl(frame, skin_dispatches, draws, decals, hud_quads, drawable_layer);
        // last_pass_timings_ is populated purely from real hardware ID3D12QueryHeap GPU timestamps inside RenderFrameExImpl.
        return ok;
    }

    bool CompileCustomMaterialShader(const Uuid7& material_id,
                                     const std::string& shader_source,
                                     bool translucent) override {
        if (!initialized_ || !material_id.IsValid() || shader_source.empty() || pbr_vs_dxil_.empty()) return false;
        std::vector<uint8_t> ps_bytes;
        if (!CompileShaderCached(shader_source, "custom_pbr_ps", "ps_6_5", ps_bytes, false)) {
            ComPtr<ID3DBlob> ps_blob, err_blob;
            if (FAILED(D3DCompile(shader_source.c_str(), shader_source.size(), "custom_mat.hlsl",
                                  nullptr, nullptr, "custom_pbr_ps", "ps_5_1",
                                  D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &ps_blob, &err_blob)) || !ps_blob) {
                return false;
            }
            ps_bytes.assign(static_cast<const uint8_t*>(ps_blob->GetBufferPointer()),
                            static_cast<const uint8_t*>(ps_blob->GetBufferPointer()) + ps_blob->GetBufferSize());
        }
        D3D12_INPUT_ELEMENT_DESC pbrLayout[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32_FLOAT,          0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"NORMAL",   0, DXGI_FORMAT_R16G16B16A16_SNORM, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT,          0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR",    0, DXGI_FORMAT_R8G8B8A8_UNORM,     0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = gfx_root_sig_.Get();
        d.InputLayout = {pbrLayout, 5};
        d.VS = {pbr_vs_dxil_.data(), pbr_vs_dxil_.size()};
        d.PS = {ps_bytes.data(), ps_bytes.size()};
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        if (translucent) {
            auto& rt = d.BlendState.RenderTarget[0];
            rt.BlendEnable = TRUE;
            rt.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
            rt.BlendOp = D3D12_BLEND_OP_ADD;
            rt.SrcBlendAlpha = D3D12_BLEND_ONE;
            rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
            rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        }
        d.SampleMask = UINT_MAX;
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 1;
        d.RTVFormats[0] = DXGI_FORMAT_B8G8R8A8_UNORM;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = translucent ? D3D12_DEPTH_WRITE_MASK_ZERO : D3D12_DEPTH_WRITE_MASK_ALL;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        ComPtr<ID3D12PipelineState> pso;
        if (FAILED(device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) return false;
        custom_material_psos_[material_id] = std::move(pso);

        if (shader_source.find("custom_pbr_mrt_ps") != std::string::npos) {
            std::vector<uint8_t> mrt_bytes;
            if (!CompileShaderCached(shader_source, "custom_pbr_mrt_ps", "ps_6_5", mrt_bytes, false)) {
                ComPtr<ID3DBlob> mrt_blob, mrt_err;
                if (SUCCEEDED(D3DCompile(shader_source.c_str(), shader_source.size(), "custom_mat_mrt.hlsl",
                                         nullptr, nullptr, "custom_pbr_mrt_ps", "ps_5_1",
                                         D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &mrt_blob, &mrt_err)) && mrt_blob) {
                    mrt_bytes.assign(static_cast<const uint8_t*>(mrt_blob->GetBufferPointer()),
                                     static_cast<const uint8_t*>(mrt_blob->GetBufferPointer()) + mrt_blob->GetBufferSize());
                }
            }
            if (!mrt_bytes.empty()) {
                auto dm = d;
                dm.PS = {mrt_bytes.data(), mrt_bytes.size()};
                dm.NumRenderTargets = 4;
                dm.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                dm.RTVFormats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                dm.RTVFormats[2] = DXGI_FORMAT_R8G8B8A8_UNORM;
                dm.RTVFormats[3] = DXGI_FORMAT_R11G11B10_FLOAT;
                dm.BlendState.RenderTarget[1].RenderTargetWriteMask = translucent ? 0 : D3D12_COLOR_WRITE_ENABLE_ALL;
                dm.BlendState.RenderTarget[2].RenderTargetWriteMask = translucent ? 0 : D3D12_COLOR_WRITE_ENABLE_ALL;
                dm.BlendState.RenderTarget[3].RenderTargetWriteMask = translucent ? 0 : D3D12_COLOR_WRITE_ENABLE_ALL;
                ComPtr<ID3D12PipelineState> mrt_pso;
                if (SUCCEEDED(device_->CreateGraphicsPipelineState(&dm, IID_PPV_ARGS(&mrt_pso)))) {
                    custom_material_mrt_psos_[material_id] = std::move(mrt_pso);
                }
            }
        }
        return true;
    }

    bool HasCachedCustomMaterialShader(const std::string& shader_source, bool /*translucent*/) const override {
        const std::string key = ComputeDxilCacheKey(shader_source, "custom_pbr_ps", "ps_6_5");
        if (dxil_mem_cache_.find(key) != dxil_mem_cache_.end()) return true;
        if (!shader_cache_path_.empty()) {
            std::error_code ec;
            return std::filesystem::is_regular_file(std::filesystem::path(shader_cache_path_) / (key + ".dxil"), ec);
        }
        return false;
    }

    std::vector<PassTimingEntry> LastPassTimings() const override {
        auto* self = const_cast<DX12RHIDevice*>(this);
        self->HarvestCompletedTimestampsNonBlocking();
        if (last_pass_timings_.empty() && self->HasPendingTimestampSlots()) {
            self->WaitForGpu();
        }
        return last_pass_timings_;
    }

    GpuFrameTimingSummary LastFrameTimingSummary() const override {
        auto* self = const_cast<DX12RHIDevice*>(this);
        self->HarvestCompletedTimestampsNonBlocking();
        if (last_frame_timing_summary_.source == EGpuPassTimingSource::Unavailable && self->HasPendingTimestampSlots()) {
            self->WaitForGpu();
        }
        return last_frame_timing_summary_;
    }

    bool RenderFrameEx(const GpuFrameConstants& frame,
                       const std::vector<GpuSkinDispatchItem>& skin_dispatches,
                       const std::vector<RenderDrawItem>& draws,
                       const std::vector<GpuHudQuad>& hud_quads,
                       void* layer) override {
        static const std::vector<GpuDecalItem> kEmptyDecals;
        return RenderFrameExImpl(frame, skin_dispatches, draws, kEmptyDecals, hud_quads, layer);
    }

    bool RenderFrameExImpl(const GpuFrameConstants& frame_in,
                           const std::vector<GpuSkinDispatchItem>& skin_dispatches,
                           const std::vector<RenderDrawItem>& draws,
                           const std::vector<GpuDecalItem>& decals,
                           const std::vector<GpuHudQuad>& hud_quads,
                           void*) {
        struct ArmedCaptureFailGuardDX12 {
            DX12RHIDevice* dev;
            ~ArmedCaptureFailGuardDX12() {
                if (dev) dev->FailArmedAsyncCaptureIfPending();
            }
        } armed_capture_guard{this};
        if (!initialized_) return false;
        const uint32_t slot = frame_slot_idx_ % kMaxFramesInFlight;
        // Issue #157: Multi-frame-in-flight pipelining (kMaxFramesInFlight = 2).
        // Wait ONLY for the oldest frame using this slot so CPU Frame N overlaps GPU Frame N-1!
        WaitForFenceValue(frame_fence_vals_[slot]);
        frame_transient_bufs_[slot].clear();
        HarvestFrameTimestampsForSlot(slot);
        struct ActiveRecordingSlotGuardDX12 {
            uint32_t& active_slot;
            explicit ActiveRecordingSlotGuardDX12(uint32_t& s, uint32_t val) : active_slot(s) { active_slot = val; }
            ~ActiveRecordingSlotGuardDX12() { active_slot = UINT_MAX; }
        } recording_slot_guard{active_recording_slot_, slot};

        auto& frame_cb_s         = frame_cb_[slot];
        auto& draw_cb_ring_s     = draw_cb_ring_[slot];
        auto& draw_cb_bytes_s    = draw_cb_ring_bytes_[slot];
        auto& pick_cb_ring_s     = pick_cb_ring_[slot];
        auto& pick_cb_bytes_s    = pick_cb_ring_bytes_[slot];
        auto& pt_face_cb_s       = pt_face_cb_[slot];
        auto& vsm_cb_s           = vsm_cb_[slot];
        auto& vsm_pt_staging_s   = vsm_pt_staging_[slot];
        auto& vsm_page_vp_cb_s   = vsm_page_vp_cb_[slot];
        auto& vsm_page_req_rb_s  = vsm_page_req_rb_[slot];
        auto& cluster_info_cb_s  = cluster_info_cb_[slot];
        auto& meshlet_cull_cb_s  = meshlet_cull_cb_[slot];
        auto& meshlet_cull_cap_s = meshlet_cull_cb_cap_[slot];
        auto& substrate_wpo_cb_s = substrate_wpo_cb_[slot];
        auto& rt_direct_cb_s     = rt_direct_cb_[slot];
        auto& svgf_cb_ring_s     = svgf_cb_ring_[slot];
        auto& sparse_atrous_cb_s = sparse_atrous_cb_ring_[slot];
        auto& post_ext_cb_s      = post_ext_cb_ring_[slot];
        auto& clouds_cb_s        = clouds_cb_[slot];
        auto& fluid_vol_cb_s     = fluid_vol_cb_[slot];
        auto& sdf_gi_cb_s        = sdf_gi_cb_[slot];
        auto& point_shadow_cb_s  = point_shadow_cb_[slot];
        auto& mpc_cb_s           = mpc_cb_[slot];
        auto& surface_cache_cb_s = surface_cache_cb_[slot];
        auto& restir_lights_s    = restir_lights_buf_[slot];
        auto& transient_bufs     = frame_transient_bufs_[slot];
        auto& frame_ts_passes_s  = frame_ts_passes_slot_[slot];

        // Flush dirty inter-frame CBs into this now-idle slot (zero mid-flight GPU data hazards!)
        if (point_shadow_cb_dirty_[slot] && point_shadow_cb_s) {
            void* p = nullptr;
            if (SUCCEEDED(point_shadow_cb_s->Map(0, nullptr, &p)) && p) {
                std::memcpy(p, &point_shadow_info_, std::min<size_t>(sizeof(point_shadow_info_), 256u));
                point_shadow_cb_s->Unmap(0, nullptr);
            }
            point_shadow_cb_dirty_[slot] = false;
        }
        if (mpc_cb_dirty_[slot] && mpc_cb_s) {
            void* p = nullptr;
            if (SUCCEEDED(mpc_cb_s->Map(0, nullptr, &p)) && p) {
                std::memcpy(p, &mpc_uniforms_, sizeof(mpc_uniforms_));
                mpc_cb_s->Unmap(0, nullptr);
            }
            mpc_cb_dirty_[slot] = false;
        }
        if (surface_cache_cb_dirty_[slot] && surface_cache_cb_s) {
            void* p = nullptr;
            if (SUCCEEDED(surface_cache_cb_s->Map(0, nullptr, &p)) && p) {
                std::memcpy(p, &surface_cache_cb_cpu_, sizeof(surface_cache_cb_cpu_));
                surface_cache_cb_s->Unmap(0, nullptr);
            }
            surface_cache_cb_dirty_[slot] = false;
        }
        if (sdf_gi_cb_dirty_[slot] && sdf_gi_cb_s) {
            void* p = nullptr;
            if (SUCCEEDED(sdf_gi_cb_s->Map(0, nullptr, &p)) && p) {
                std::memcpy(p, &sdf_gi_cb_cpu_, sizeof(sdf_gi_cb_cpu_));
                sdf_gi_cb_s->Unmap(0, nullptr);
            }
            sdf_gi_cb_dirty_[slot] = false;
        }
        if (restir_lights_dirty_[slot]) {
            SyncRestirLightsToSlot(slot);
        }

        const uint64_t cur_frame = frame_count_++;

        GpuFrameConstants frame = frame_in;
        FinalizeFrameCameraRelativeProjection(frame);

        void* cb_ptr = nullptr;
        if (SUCCEEDED(frame_cb_s->Map(0, nullptr, &cb_ptr))) {
            std::memcpy(cb_ptr, &frame, sizeof(GpuFrameConstants));
            frame_cb_s->Unmap(0, nullptr);
        }

        if (visbuf_enabled_ && !draws.empty() && !meshlet_cache_.empty()) {
            EnsureVisBufPipelines();
            EnsureVisBufTargets();
        }
        const bool run_visbuf = visbuf_enabled_ && visbuf_clear_pso_ && visbuf_sw_raster_pso_ &&
                                visbuf_classify_pso_ && visbuf_shade_pso_ &&
                                visbuf_sw_depth_ && visbuf_sw_vis_ && visbuf_tiles_ && visbuf_stats_buf_ &&
                                !draws.empty() && !meshlet_cache_.empty();
        bool any_moved_draw = false;
        for (const auto& d : draws) {
            if (!d.shadow_only && (d.has_prev_model || d.has_skinned_prev_pos)) { any_moved_draw = true; break; }
        }
        // Issue #156/#146: Drop cur_frame <= 1u so large static scenes (Bistro >256 draws) never eagerly allocate
        // 24.9 MB velocity_rt_/actor_pick_rt_ or run an unused Aux MRT pass on Frame 0/1!
        const bool want_aux_mrt = !draws.empty() &&
                                  (draws.size() <= 256u || !skin_dispatches.empty() || any_moved_draw || run_visbuf);
        if (want_aux_mrt) {
            EnsureAuxTargets();
            EnsureAuxMrtPipelines(!skin_dispatches.empty() || any_moved_draw);
        }
        const bool run_aux_mrt = want_aux_mrt && aux_mrt_pso_ != nullptr && velocity_rt_ != nullptr && actor_pick_rt_ != nullptr;

        // Pre-resolve draw texture SRVs & hardware sRGB flags ONCE per frame (eliminates 3x hash lookups per pass, #157 + #145)
        scratch_draw_albedo_srv_.resize(draws.size());
        scratch_draw_norm_srv_.resize(draws.size());
        scratch_draw_rough_srv_.resize(draws.size());
        scratch_draw_albedo_srgb_.resize(draws.size());
        for (size_t i = 0; i < draws.size(); ++i) {
            const auto& d = draws[i];
            uint32_t asrv = white_srv_index_;
            uint8_t asrgb = 0u;
            const Uuid7 slot0_id = d.custom_texture_ids[0].IsValid() ? d.custom_texture_ids[0] : d.texture_id;
            if (slot0_id.IsValid()) {
                auto tit = texture_cache_.find(slot0_id);
                if (tit != texture_cache_.end()) {
                    asrv = tit->second.srv_index;
                    asrgb = tit->second.is_hw_srgb ? 1u : 0u;
                }
            }
            uint32_t nsrv = flat_normal_srv_index_;
            if (d.normal_texture_id.IsValid()) {
                auto tit = texture_cache_.find(d.normal_texture_id);
                if (tit != texture_cache_.end()) nsrv = tit->second.srv_index;
            }
            uint32_t rsrv = white_srv_index_;
            if (d.roughness_texture_id.IsValid()) {
                auto tit = texture_cache_.find(d.roughness_texture_id);
                if (tit != texture_cache_.end()) rsrv = tit->second.srv_index;
            }
            scratch_draw_albedo_srv_[i] = asrv;
            scratch_draw_norm_srv_[i] = nsrv;
            scratch_draw_rough_srv_[i] = rsrv;
            scratch_draw_albedo_srgb_[i] = asrgb;
        }

        const size_t draw_stride = (sizeof(GpuDrawUniforms) + 255u) & ~255u;
        const size_t pick_stride = (sizeof(PickVelCBData) + 255u) & ~255u;
        if (!draws.empty()) {
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            const UINT64 draw_need = static_cast<UINT64>(draw_stride) * draws.size();
            if (!draw_cb_ring_s || draw_need > draw_cb_bytes_s) {
                const UINT64 alloc_bytes = std::max<UINT64>(draw_need, draw_cb_bytes_s * 2u);
                auto rd = MakeBufferDesc(alloc_bytes);
                ComPtr<ID3D12Resource> new_ring;
                if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&new_ring)))) {
                    return false;
                }
                draw_cb_ring_s = std::move(new_ring);
                draw_cb_bytes_s = alloc_bytes;
            }
            uint8_t* p = nullptr;
            if (SUCCEEDED(draw_cb_ring_s->Map(0, nullptr, reinterpret_cast<void**>(&p))) && p) {
                for (size_t i = 0; i < draws.size(); ++i) {
                    GpuDrawUniforms du = draws[i].uniforms;
                    // Issue #145: Signal hardware sRGB decode (2.0) when albedo texture is uploaded as _SRGB!
                    if (du.material_params[3] > 0.5f && scratch_draw_albedo_srgb_[i] != 0u) {
                        du.material_params[3] = 2.0f;
                    }
                    std::memcpy(p + i * draw_stride, &du, sizeof(GpuDrawUniforms));
                }
                draw_cb_ring_s->Unmap(0, nullptr);
            }
            if (run_aux_mrt) {
                const UINT64 pick_need = static_cast<UINT64>(pick_stride) * draws.size();
                if (!pick_cb_ring_s || pick_need > pick_cb_bytes_s) {
                    const UINT64 alloc_bytes = std::max<UINT64>(pick_need, pick_cb_bytes_s * 2u);
                    auto prd = MakeBufferDesc(alloc_bytes);
                    ComPtr<ID3D12Resource> new_pick;
                    if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &prd,
                                                                   D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&new_pick)))) {
                        pick_cb_ring_s = std::move(new_pick);
                        pick_cb_bytes_s = alloc_bytes;
                    }
                }
                uint8_t* pp = nullptr;
                if (pick_cb_ring_s && SUCCEEDED(pick_cb_ring_s->Map(0, nullptr, reinterpret_cast<void**>(&pp))) && pp) {
                    for (size_t i = 0; i < draws.size(); ++i) {
                        PickVelCBData pv{};
                        pv.prev_model = draws[i].has_prev_model ? draws[i].prev_model : draws[i].uniforms.model;
                        pv.pick_info[0] = draws[i].actor_pick_id;
                        std::memcpy(pp + i * pick_stride, &pv, sizeof(pv));
                    }
                    pick_cb_ring_s->Unmap(0, nullptr);
                }
            }
        }

        for (const auto& d : draws) {
            if (d.vertices && d.vertex_count > 0 && d.indices && d.index_count > 0) {
                UploadStaticMesh(d.mesh_id, d.vertices, d.vertex_count, d.indices, d.index_count, d.geometry_revision);
            } else if (mesh_cache_.find(d.mesh_id) == mesh_cache_.end()) {
                const Uuid7 ml_key = d.meshlet_id.IsValid() ? d.meshlet_id : d.mesh_id;
                auto mit = meshlet_cache_.find(ml_key);
                if (mit != meshlet_cache_.end()) {
                    EnsureStaticMeshFromMeshlet(d.mesh_id, mit->second.cpu);
                }
            }
        }
        FlushPendingDefaultUploads();

        // Batched GPU skinning setup (Issues #131 & #132: retained previous deformed positions + full index/history/BLAS invalidation)
        const uint64_t frame_seq = cur_frame + 1u;
        struct ReadySkinDX12 {
            ID3D12Resource* base_vb;
            ID3D12Resource* bone_buf;
            ID3D12Resource* prev_bone_buf;
            ID3D12Resource* delta_buf;
            ID3D12Resource* out_vb;
            ID3D12Resource* prev_out_vb;
            uint32_t vertex_count;
            uint32_t bone_count;
            uint32_t dense_delta_count;
            uint32_t prev_mode; // 0=reset/none, 1=prev_bones compute, 2=retain previous out_vb via CopyResource
        };
        std::vector<ReadySkinDX12> ready_skins;
        if (!skin_dispatches.empty()) {
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
            GpuMat4 identity{};
            identity.m[0] = identity.m[5] = identity.m[10] = identity.m[15] = 1.f;
            GpuMorphDelta dummy_delta{};
            for (const auto& sd : skin_dispatches) {
                auto sait = skinned_assets_.find(sd.asset_id);
                if (sait == skinned_assets_.end() || !sait->second.base_vb || !sait->second.ib) continue;
                const auto& sa = sait->second;
                const uint32_t vcnt = sd.vertex_count ? sd.vertex_count : sa.vertex_count;
                auto& inst = mesh_cache_[sd.instance_mesh_id];
                const bool had_prior_binding = inst.prev_pose_valid;
                const bool was_drawn_last_frame = had_prior_binding && (inst.last_drawn_frame + 1u == frame_seq);
                const bool need_vb_alloc = (!inst.vb || inst.vertex_count != vcnt);
                const bool asset_or_topo_changed = need_vb_alloc ||
                    (inst.bound_asset_id != sd.asset_id) ||
                    (inst.bound_asset_revision != sa.upload_revision) ||
                    (inst.ib.Get() != sa.ib.Get()) ||
                    (inst.index_count != sa.index_count) ||
                    (inst.index_format != sa.index_format) ||
                    (inst.index_stride != sa.index_stride);

                if (need_vb_alloc || asset_or_topo_changed) {
                    // Issue #157: Drain in-flight pipelined Frame N-1 before replacing/erasing live VB, prev_vb, or BLAS!
                    if (inst.vb || inst.prev_vb || rt_blas_cache_.find(sd.instance_mesh_id) != rt_blas_cache_.end()) {
                        WaitForGpu();
                    }
                }
                if (need_vb_alloc) {
                    if (!inst.dedup_shared) {
                        allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, inst.gpu_bytes);
                    }
                    const UINT64 obytes = sizeof(GpuVertex) * vcnt;
                    auto ord = MakeBufferDesc(obytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                    if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ord,
                                                                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                                                                nullptr, IID_PPV_ARGS(&inst.vb)))) continue;
                    inst.prev_vb.Reset();
                    inst.vertex_count = vcnt;
                    inst.owns_ib = false;
                    inst.dedup_shared = false;
                    inst.gpu_bytes = obytes;
                    allocated_gpu_bytes_ += obytes;
                }
                // Issue #132: Always update index binding, count, and index width independently of vertex allocation reuse.
                inst.ib = sa.ib;
                inst.index_count = sa.index_count;
                inst.index_format = sa.index_format;
                inst.index_stride = sa.index_stride;
                inst.is_skinned_inst = true;

                if (asset_or_topo_changed) {
                    inst.bound_asset_id = sd.asset_id;
                    inst.bound_asset_revision = sa.upload_revision;
                    inst.prev_pose_valid = false;
                    inst.has_prev_pos = false;
                    rt_blas_cache_.erase(sd.instance_mesh_id);
                }

                uint32_t prev_mode = 0u;
                ID3D12Resource* prev_out_ptr = nullptr;
                ComPtr<ID3D12Resource> prev_bone_buf;
                if (!asset_or_topo_changed && !sd.reset_motion_history && was_drawn_last_frame) {
                    if (!inst.prev_vb) {
                        const UINT64 obytes = sizeof(GpuVertex) * vcnt;
                        auto ord = MakeBufferDesc(obytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                        if (SUCCEEDED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ord,
                                                                       D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                                                                       nullptr, IID_PPV_ARGS(&inst.prev_vb)))) {
                            inst.gpu_bytes += obytes;
                            allocated_gpu_bytes_ += obytes;
                        }
                    }
                    if (inst.prev_vb) {
                        prev_mode = 2u;
                        prev_out_ptr = inst.prev_vb.Get();
                        inst.has_prev_pos = true;
                    } else {
                        inst.has_prev_pos = false;
                    }
                } else if (!had_prior_binding && !sd.reset_motion_history &&
                           sd.prev_bone_matrices && sd.bone_count > 0) {
                    if (!inst.prev_vb) {
                        const UINT64 obytes = sizeof(GpuVertex) * vcnt;
                        auto ord = MakeBufferDesc(obytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                        if (SUCCEEDED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ord,
                                                                       D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                                                                       nullptr, IID_PPV_ARGS(&inst.prev_vb)))) {
                            inst.gpu_bytes += obytes;
                            allocated_gpu_bytes_ += obytes;
                        }
                    }
                    auto pbrd = MakeBufferDesc(sizeof(GpuMat4) * std::max(1u, sd.bone_count));
                    if (inst.prev_vb && SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &pbrd,
                                                                                   D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                                                   IID_PPV_ARGS(&prev_bone_buf)))) {
                        void* pbp = nullptr;
                        if (SUCCEEDED(prev_bone_buf->Map(0, nullptr, &pbp))) {
                            std::memcpy(pbp, sd.prev_bone_matrices, sizeof(GpuMat4) * sd.bone_count);
                            prev_bone_buf->Unmap(0, nullptr);
                        }
                        prev_mode = 1u;
                        prev_out_ptr = inst.prev_vb.Get();
                        inst.has_prev_pos = true;
                    } else {
                        inst.has_prev_pos = false;
                    }
                } else {
                    prev_mode = 0u;
                    inst.has_prev_pos = false;
                }
                ComPtr<ID3D12Resource> bone_buf, delta_buf;
                auto brd = MakeBufferDesc(sizeof(GpuMat4) * std::max(1u, sd.bone_count));
                device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &brd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&bone_buf));
                void* bp = nullptr;
                if (bone_buf && SUCCEEDED(bone_buf->Map(0, nullptr, &bp))) {
                    std::memcpy(bp, (sd.bone_count > 0 && sd.bone_matrices) ? sd.bone_matrices : &identity,
                                sizeof(GpuMat4) * std::max(1u, sd.bone_count));
                    bone_buf->Unmap(0, nullptr);
                }
                std::vector<GpuMorphDelta> dense;
                if (sd.morph_delta_count > 0 && sd.morph_deltas) {
                    uint32_t max_id = 0;
                    for (uint32_t i = 0; i < sd.morph_delta_count; ++i) {
                        if (sd.morph_deltas[i].source_vertex_id > max_id && sd.morph_deltas[i].source_vertex_id < 4000000u)
                            max_id = sd.morph_deltas[i].source_vertex_id;
                    }
                    dense.resize(static_cast<size_t>(max_id) + 1u);
                    for (uint32_t i = 0; i < sd.morph_delta_count; ++i) {
                        const auto& s = sd.morph_deltas[i];
                        if (s.source_vertex_id >= dense.size()) continue;
                        auto& dst = dense[s.source_vertex_id];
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
                const uint32_t dcnt = static_cast<uint32_t>(dense.size());
                auto drd = MakeBufferDesc(sizeof(GpuMorphDelta) * std::max(1u, dcnt));
                device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &drd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&delta_buf));
                void* dp = nullptr;
                if (delta_buf && SUCCEEDED(delta_buf->Map(0, nullptr, &dp))) {
                    std::memcpy(dp, dcnt > 0 ? dense.data() : &dummy_delta, sizeof(GpuMorphDelta) * std::max(1u, dcnt));
                    delta_buf->Unmap(0, nullptr);
                }
                // Issue #133: Compute CPU deformed local bounds + deform_revision hash for VSM/CSM invalidation
                {
                    FBox base_bb = sa.local_bounds;
                    if (base_bb.IsValid) {
                        double max_morph_pad = 0.0;
                        for (uint32_t di = 0; di < dcnt; ++di) {
                            const auto& d = dense[di];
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
                        if (sd.bone_count > 0 && sd.bone_matrices) {
                            for (uint32_t bi = 0; bi < sd.bone_count; ++bi) {
                                FBox bxf = TransformLocalBoxDX12(base_bb, sd.bone_matrices[bi]);
                                if (bxf.IsValid) {
                                    ExpandBoxPointDX12(deformed_bb, bxf.Min);
                                    ExpandBoxPointDX12(deformed_bb, bxf.Max);
                                }
                            }
                        } else {
                            deformed_bb = base_bb;
                        }
                        inst.local_bounds = deformed_bb;
                    }
                    uint64_t pm_hash = 14695981039346656037ULL;
                    auto mixPm = [&](uint64_t v) { pm_hash ^= v; pm_hash *= 1099511628211ULL; };
                    mixPm(static_cast<uint64_t>(std::hash<Uuid7>{}(sd.asset_id)));
                    mixPm(sa.upload_revision);
                    mixPm(static_cast<uint64_t>(sd.bone_count));
                    if (sd.bone_count > 0 && sd.bone_matrices) {
                        for (uint32_t bi = 0; bi < sd.bone_count; ++bi) {
                            uint64_t mw[8];
                            std::memcpy(mw, sd.bone_matrices[bi].m, sizeof(mw));
                            for (int w = 0; w < 8; ++w) mixPm(mw[w]);
                        }
                    }
                    mixPm(static_cast<uint64_t>(dcnt));
                    for (uint32_t di = 0; di < dcnt; ++di) {
                        const auto& d = dense[di];
                        if (d.weight == 0.f && d.pos_delta[0] == 0.f && d.pos_delta[1] == 0.f && d.pos_delta[2] == 0.f) continue;
                        uint64_t dw[4];
                        std::memcpy(dw, &d, sizeof(dw));
                        for (int w = 0; w < 4; ++w) mixPm(dw[w]);
                    }
                    if (asset_or_topo_changed || pm_hash != inst.last_pose_morph_hash) {
                        inst.last_pose_morph_hash = pm_hash;
                        inst.deform_revision++;
                    }
                }
                inst.prev_pose_valid = true;
                inst.last_skinned_frame = frame_seq;
                ready_skins.push_back({sa.base_vb.Get(), bone_buf.Get(), prev_bone_buf.Get(),
                                       delta_buf.Get(), inst.vb.Get(), prev_out_ptr, vcnt, sd.bone_count, dcnt, prev_mode});
                transient_bufs.push_back(std::move(bone_buf));
                if (prev_bone_buf) transient_bufs.push_back(std::move(prev_bone_buf));
                transient_bufs.push_back(std::move(delta_buf));
            }
        }

        // Persistent per-slot instanced model matrix buffer (zero per-frame CreateCommittedResource, #157)
        auto& draw_inst_offsets = scratch_draw_inst_offsets_;
        draw_inst_offsets.assign(draws.size(), 0u);
        auto& inst_scratch = scratch_inst_mats_;
        inst_scratch.clear();
        for (size_t i = 0; i < draws.size(); ++i) {
            if (draws[i].instance_models && draws[i].instance_count > 1) {
                draw_inst_offsets[i] = inst_scratch.size();
                inst_scratch.insert(inst_scratch.end(), draws[i].instance_models,
                                    draws[i].instance_models + draws[i].instance_count);
            }
        }
        ID3D12Resource* inst_buf = nullptr;
        if (!inst_scratch.empty()) {
            const UINT64 need_bytes = static_cast<UINT64>(sizeof(GpuMat4) * inst_scratch.size());
            if (!inst_buf_ring_[slot] || need_bytes > inst_buf_cap_[slot]) {
                const UINT64 new_cap = std::max<UINT64>(need_bytes, std::max<UINT64>(inst_buf_cap_[slot] * 2ull, 4096ull));
                auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
                auto ird = MakeBufferDesc(new_cap);
                ComPtr<ID3D12Resource> nb;
                if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &ird,
                                                               D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&nb)))) {
                    inst_buf_ring_[slot] = std::move(nb);
                    inst_buf_cap_[slot] = new_cap;
                }
            }
            if (inst_buf_ring_[slot]) {
                void* p = nullptr;
                if (SUCCEEDED(inst_buf_ring_[slot]->Map(0, nullptr, &p)) && p) {
                    std::memcpy(p, inst_scratch.data(), static_cast<size_t>(need_bytes));
                    inst_buf_ring_[slot]->Unmap(0, nullptr);
                }
                inst_buf = inst_buf_ring_[slot].Get();
            }
        }

        // Persistent per-slot HUD vertex buffer (zero per-frame CreateCommittedResource, #157)
        ID3D12Resource* hud_vb = nullptr;
        auto& hud_verts = scratch_hud_verts_;
        hud_verts.clear();
        if (!hud_quads.empty()) {
            hud_verts.reserve(hud_quads.size() * 6);
            auto toNdcX = [this](float px) { return (px / static_cast<float>(width_)) * 2.f - 1.f; };
            auto toNdcY = [this](float py) { return 1.f - (py / static_cast<float>(height_)) * 2.f; };
            for (const auto& q : hud_quads) {
                float x0 = toNdcX(q.x), y0 = toNdcY(q.y);
                float x1 = toNdcX(q.x + q.w), y1 = toNdcY(q.y + q.h);
                HudVertexGpu v0{{x0, y0}, {q.u0, q.v0}, {q.r, q.g, q.b, q.a}, q.is_text, {0,0,0}};
                HudVertexGpu v1{{x1, y0}, {q.u1, q.v0}, {q.r, q.g, q.b, q.a}, q.is_text, {0,0,0}};
                HudVertexGpu v2{{x1, y1}, {q.u1, q.v1}, {q.r, q.g, q.b, q.a}, q.is_text, {0,0,0}};
                HudVertexGpu v3{{x0, y1}, {q.u0, q.v1}, {q.r, q.g, q.b, q.a}, q.is_text, {0,0,0}};
                hud_verts.push_back(v0); hud_verts.push_back(v1); hud_verts.push_back(v2);
                hud_verts.push_back(v0); hud_verts.push_back(v2); hud_verts.push_back(v3);
            }
            const UINT64 need_bytes = static_cast<UINT64>(sizeof(HudVertexGpu) * hud_verts.size());
            if (!hud_vb_ring_[slot] || need_bytes > hud_vb_cap_[slot]) {
                const UINT64 new_cap = std::max<UINT64>(need_bytes, std::max<UINT64>(hud_vb_cap_[slot] * 2ull, 4096ull));
                auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
                auto hrd = MakeBufferDesc(new_cap);
                ComPtr<ID3D12Resource> nb;
                if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &hrd,
                                                               D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&nb)))) {
                    hud_vb_ring_[slot] = std::move(nb);
                    hud_vb_cap_[slot] = new_cap;
                }
            }
            if (hud_vb_ring_[slot]) {
                void* p = nullptr;
                if (SUCCEEDED(hud_vb_ring_[slot]->Map(0, nullptr, &p)) && p) {
                    std::memcpy(p, hud_verts.data(), static_cast<size_t>(need_bytes));
                    hud_vb_ring_[slot]->Unmap(0, nullptr);
                }
                hud_vb = hud_vb_ring_[slot].Get();
            }
        }

        // Update persistent Wave 7/8 + Phase 4A VisBuf buffers (zero per-frame allocs steady-state, 1024+ SM6.6 bindless, LRU compaction)
        uint32_t vb_cand_meshlets = 0, vb_draw_count = 0, vb_transient_allocs = 0;
        uint32_t vb_bindless_tex_count = 0;
        const bool use_visbuf_indirect = (visbuf_build_tasks_pso_ && visbuf_dispatch_cmd_sig_);
        const bool use_visbuf_sm66 = (visbuf_sm66_supported_ && visbuf_sm66_enabled_ &&
                                      visbuf_sw_raster_sm66_pso_ && visbuf_shade_sm66_pso_);
        if (run_visbuf) {
            ++vb_frame_seq_;
            // Safe LRU pool reset-compaction when persistent pool nears capacity or accumulates stale/LRU entries
            // (checking live_recent vs total prevents per-frame WaitForGpu + re-upload thrashing on >4M-vert scenes!)
            constexpr uint32_t kDx12VbMaxVerts    = 4u * 1024u * 1024u;
            constexpr uint32_t kDx12VbMaxMeshlets = 512u * 1024u;
            constexpr uint64_t kDx12VbLruAge      = 60u;
            if (vb_pool_verts_count_ > 0u || vb_pool_meshlets_count_ > 0u) {
                uint32_t live_recent_verts = 0u, live_recent_meshlets = 0u, expired_entries = 0u;
                for (const auto& [mid, pa] : vb_mesh_pool_allocs_) {
                    if (vb_frame_seq_ <= pa.last_used_frame + kDx12VbLruAge) {
                        live_recent_verts += pa.vert_count;
                        live_recent_meshlets += pa.meshlet_count;
                    } else {
                        expired_entries++;
                    }
                }
                const uint32_t dead_verts = (vb_pool_verts_count_ > live_recent_verts)
                    ? (vb_pool_verts_count_ - live_recent_verts) : 0u;
                const uint32_t dead_meshlets = (vb_pool_meshlets_count_ > live_recent_meshlets)
                    ? (vb_pool_meshlets_count_ - live_recent_meshlets) : 0u;
                const bool over_cap_reclaimable =
                    (vb_pool_verts_count_ > kDx12VbMaxVerts && dead_verts >= (vb_pool_verts_count_ / 8u)) ||
                    (vb_pool_meshlets_count_ > kDx12VbMaxMeshlets && dead_meshlets >= (vb_pool_meshlets_count_ / 8u));
                const bool stale_churn_reclaimable =
                    (vb_pool_stale_erases_ >= 32u && dead_verts > 0u) ||
                    (expired_entries >= 32u && dead_verts >= 65536u);
                if (over_cap_reclaimable || stale_churn_reclaimable) {
                    WaitForGpu();
                    vb_mesh_pool_allocs_.clear();
                    vb_pool_verts_.Reset(); vb_pool_verts_cap_ = 0; vb_pool_verts_count_ = 0;
                    vb_pool_meshlets_.Reset(); vb_pool_meshlets_cap_ = 0; vb_pool_meshlets_count_ = 0;
                    vb_pool_mverts_.Reset(); vb_pool_mverts_cap_ = 0; vb_pool_mverts_count_ = 0;
                    vb_pool_mtris_.Reset(); vb_pool_mtris_cap_ = 0; vb_pool_mtris_count_ = 0;
                    vb_pool_stale_erases_ = 0u;
                    vb_pool_compactions_++;
                }
            }

            std::unordered_set<uint32_t> vb_unique_srvs;
            vb_draw_list_scratch_.clear();
            for (const auto& d : draws) {
                auto mit = meshlet_cache_.find(d.mesh_id);
                if (mit == meshlet_cache_.end() || mit->second.cpu.meshlets.empty() || mit->second.cpu.lod_positions.empty()) continue;
                auto& cm = mit->second;
                VisBufPoolAlloc alloc{};
                if (!EnsureVisBufMeshInPool(d.mesh_id, cm, alloc, vb_transient_allocs)) continue;

                uint32_t alb_srv = 0u, norm_srv = 0u, mra_srv = 0u;
                uint32_t packed_meta = (std::max(1u, std::min(cm.cpu.lod_count, 255u)) << 8u);
                if (use_visbuf_sm66) {
                    if (d.texture_id.IsValid()) {
                        auto tit = texture_cache_.find(d.texture_id);
                        if (tit != texture_cache_.end()) {
                            alb_srv = tit->second.srv_index;
                            if (alb_srv > 0u) vb_unique_srvs.insert(alb_srv);
                            if (tit->second.is_hw_srgb) packed_meta |= 1u;
                        }
                    }
                    if (d.normal_texture_id.IsValid()) {
                        auto nit = texture_cache_.find(d.normal_texture_id);
                        if (nit != texture_cache_.end()) {
                            norm_srv = nit->second.srv_index;
                            if (norm_srv > 0u) vb_unique_srvs.insert(norm_srv);
                        }
                    }
                    if (d.roughness_texture_id.IsValid()) {
                        auto rit = texture_cache_.find(d.roughness_texture_id);
                        if (rit != texture_cache_.end()) {
                            mra_srv = rit->second.srv_index;
                            if (mra_srv > 0u) {
                                vb_unique_srvs.insert(mra_srv);
                                const float mf = d.uniforms.material_flags[1];
                                uint32_t rmode = 1u;
                                if (mf > 4.5f) rmode = 5u;
                                else if (mf > 3.5f) rmode = 4u;
                                else if (mf > 2.5f) rmode = 3u;
                                else if (mf > 1.5f) rmode = 2u;
                                packed_meta |= (rmode << 1u);
                            }
                        }
                    }
                }
                uint32_t feat_mask = 1u;
                if (alb_srv > 0u) feat_mask |= (1u << 1u);
                if (norm_srv > 0u) feat_mask |= (1u << 2u);
                if (d.uniforms.extra_params[2] > 0.001f) feat_mask |= (1u << 3u);
                if (d.uniforms.material_params[1] > 0.05f || mra_srv > 0u || d.uniforms.material_params[2] > 0.05f) feat_mask |= (1u << 4u);

                VisBufDrawDescData dd{};
                dd.model = d.uniforms.model;
                std::memcpy(dd.base_color, d.uniforms.base_color, sizeof(dd.base_color));
                dd.mat_params[0] = d.uniforms.material_params[1]; // metallic
                dd.mat_params[1] = d.uniforms.material_params[0]; // roughness
                dd.mat_params[2] = d.uniforms.extra_params[2];    // emissive strength
                dd.mat_params[3] = d.uniforms.material_flags[2];
                if (d.bound_radius > 0.0f) {
                    dd.bound_center_radius[0] = d.bound_origin[0];
                    dd.bound_center_radius[1] = d.bound_origin[1];
                    dd.bound_center_radius[2] = d.bound_origin[2];
                    dd.bound_center_radius[3] = d.bound_radius;
                } else {
                    dd.bound_center_radius[0] = d.uniforms.model.m[12];
                    dd.bound_center_radius[1] = d.uniforms.model.m[13];
                    dd.bound_center_radius[2] = d.uniforms.model.m[14];
                    dd.bound_center_radius[3] = 0.0f;
                }
                dd.mesh_offsets[0] = alloc.vert_off;
                dd.mesh_offsets[1] = alloc.meshlet_off;
                dd.mesh_offsets[2] = alloc.mvert_off;
                dd.mesh_offsets[3] = alloc.mtri_off;
                dd.tex_indices[0] = alb_srv;
                dd.tex_indices[1] = norm_srv;
                dd.tex_indices[2] = mra_srv;
                dd.tex_indices[3] = feat_mask;
                dd.meshlet_range[0] = alloc.meshlet_count;
                dd.meshlet_range[1] = vb_cand_meshlets;
                dd.meshlet_range[2] = static_cast<uint32_t>(vb_draw_list_scratch_.size());
                dd.meshlet_range[3] = packed_meta;
                vb_cand_meshlets += alloc.meshlet_count;
                vb_draw_list_scratch_.push_back(dd);
            }
            vb_bindless_tex_count = static_cast<uint32_t>(vb_unique_srvs.size());
            if (vb_cand_meshlets > 0u && use_visbuf_indirect) {
                vb_draw_count = static_cast<uint32_t>(vb_draw_list_scratch_.size());
                if (!EnsureVisBufFrameBuffers(slot, vb_draw_count, vb_cand_meshlets, vb_transient_allocs)) {
                    vb_cand_meshlets = 0u;
                } else {
                    std::memcpy(vb_draws_mapped_[slot], vb_draw_list_scratch_.data(),
                                static_cast<size_t>(vb_draw_count) * sizeof(VisBufDrawDescData));
                    float vb_cluster_err_px = 1.0f;
                    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioVisBuf.ClusterErrorPx"))) {
                        vb_cluster_err_px = std::clamp(cv->GetFloat(), 0.0f, 32.0f);
                    }
                    const float vp_col1_len = std::sqrt(frame.view_proj.m[1] * frame.view_proj.m[1] +
                                                        frame.view_proj.m[5] * frame.view_proj.m[5] +
                                                        frame.view_proj.m[9] * frame.view_proj.m[9]);
                    const float vb_proj_y_scale = std::max(vp_col1_len * 0.5f * static_cast<float>(height_), 1.0f);

                    VisBufCBData vcb{};
                    vcb.dims_counts[0] = static_cast<uint32_t>(width_);
                    vcb.dims_counts[1] = static_cast<uint32_t>(height_);
                    vcb.dims_counts[2] = 0u; // driven by GPU ExecuteIndirect count
                    vcb.dims_counts[3] = vb_draw_count;
                    vcb.tile_flags[0] = (static_cast<uint32_t>(width_) + 15u) / 16u;
                    vcb.tile_flags[1] = (static_cast<uint32_t>(height_) + 15u) / 16u;
                    const uint32_t vb_aaa_flags = static_cast<uint32_t>(frame.jitter_params[3]);
                    vcb.tile_flags[3] = (visbuf_depth_resolve_ ? 1u : 0u) |
                                        (((vb_aaa_flags & kRhiAaaFlagSpecularAA) != 0u) ? 2u : 0u) |
                                        (visbuf_tile_classify_ ? 4u : 0u) |
                                        (sky_aerial_lut_valid_ ? 8u : 0u) |
                                        (surface_cache_enabled_ ? 16u : 0u);
                    std::memcpy(vcb.cam_pos, frame.camera_pos, 12); vcb.cam_pos[3] = frame.sun_dir[3];
                    std::memcpy(vcb.sun_dir, frame.sun_dir, 12); vcb.sun_dir[3] = frame.sun_color[3];
                    std::memcpy(vcb.sun_col, frame.sun_color, 16);
                    std::memcpy(vcb.sky_col, frame.sky_color, 16);
                    vcb.view_proj = frame.view_proj;
                    const float* m = frame.view_proj.m;
                    auto setVbPlane = [&](int idx, float a, float b, float c, float d) {
                        float inv = 1.0f / std::max(std::sqrt(a * a + b * b + c * c), 1e-6f);
                        vcb.frustum_planes[idx][0] = a * inv;
                        vcb.frustum_planes[idx][1] = b * inv;
                        vcb.frustum_planes[idx][2] = c * inv;
                        vcb.frustum_planes[idx][3] = d * inv;
                    };
                    setVbPlane(0, m[3] + m[0], m[7] + m[4], m[11] + m[8],  m[15] + m[12]);
                    setVbPlane(1, m[3] - m[0], m[7] - m[4], m[11] - m[8],  m[15] - m[12]);
                    setVbPlane(2, m[3] + m[1], m[7] + m[5], m[11] + m[9],  m[15] + m[13]);
                    setVbPlane(3, m[3] - m[1], m[7] - m[5], m[11] - m[9],  m[15] - m[13]);
                    setVbPlane(4, m[2],        m[6],        m[10],         m[14]);
                    setVbPlane(5, m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);
                    vcb.bindless_indices[0] = vb_srv_draws_[slot];
                    vcb.bindless_indices[1] = vb_srv_tasks_;
                    vcb.bindless_indices[2] = vb_srv_meshlets_;
                    vcb.bindless_indices[3] = vb_srv_mverts_;
                    vcb.bindless_indices2[0] = vb_srv_mtris_;
                    vcb.bindless_indices2[1] = vb_srv_verts_;
                    vcb.bindless_indices2[2] = vb_tasks_cap_;
                    vcb.bindless_indices2[3] = vb_cand_meshlets;
                    vcb.proj_depth_params[0] = frame.proj_depth_params[0];
                    vcb.proj_depth_params[1] = frame.proj_depth_params[1];
                    vcb.proj_depth_params[2] = frame.jitter_params[0];
                    vcb.proj_depth_params[3] = frame.jitter_params[1];
                    std::memcpy(vcb.eye_clip, frame.curr_eye_clip, 16);
                    vcb.lod_params[0] = vb_proj_y_scale;
                    vcb.lod_params[1] = vb_cluster_err_px;
                    vcb.lod_params[2] = 0.0f;
                    vcb.lod_params[3] = 0.0f;
                    std::memcpy(vb_cb_mapped_[slot], &vcb, sizeof(vcb));
                }
            }
        }

        frame_cmd_allocs_[slot]->Reset();
        cmd_list_->Reset(frame_cmd_allocs_[slot].Get(), nullptr);

        const uint32_t ts_base = slot * kTsQueriesPerSlot;
        frame_ts_passes_s.clear();
        uint32_t next_ts_slot = 2u;
        auto tsBegin = [&](const char* name) -> int {
            if (!ts_query_heap_ || next_ts_slot + 2u > kTsQueriesPerSlot) return -1;
            const uint32_t qs = next_ts_slot++;
            const uint32_t qe = next_ts_slot++;
            cmd_list_->EndQuery(ts_query_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts_base + qs);
            frame_ts_passes_s.push_back({name, qs, qe});
            return static_cast<int>(frame_ts_passes_s.size() - 1u);
        };
        auto tsEnd = [&](int idx) {
            if (idx < 0 || !ts_query_heap_) return;
            cmd_list_->EndQuery(ts_query_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                                ts_base + frame_ts_passes_s[static_cast<size_t>(idx)].q_end);
        };

        if (ts_query_heap_) cmd_list_->EndQuery(ts_query_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts_base + 0u);

        ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get()};
        cmd_list_->SetDescriptorHeaps(1, heaps);

        auto srvGpuHandle = [&](uint32_t idx) {
            D3D12_GPU_DESCRIPTOR_HANDLE h = srv_heap_->GetGPUDescriptorHandleForHeapStart();
            h.ptr += static_cast<SIZE_T>(idx) * srv_step_;
            return h;
        };

        // Pass 0b: Real GPU GGX BRDF LUT (once) & Prefiltered 64x64x6 HDR Sky IBL Cubemap (on sun/sky change)
        const float cur_ibl_sun[10] = {
            frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2], frame.sun_dir[3],
            frame.sun_color[0], frame.sun_color[1], frame.sun_color[2],
            frame.sky_color[0], frame.sky_color[1], frame.sky_color[2]
        };
        bool ibl_dirty = !sky_ibl_valid_ || !last_ibl_sun_valid_;
        if (!ibl_dirty) {
            for (int k = 0; k < 10; ++k) {
                if (std::fabs(cur_ibl_sun[k] - last_ibl_sun_[k]) > 1e-4f) { ibl_dirty = true; break; }
            }
        }
        bool aerial_dirty = !sky_aerial_lut_valid_ || ibl_dirty;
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
        const bool need_static_atmo = !sky_atmo_static_luts_baked_ && sky_atmo_rs_ && sky_trans_pso_ && sky_ms_pso_ &&
                                      sky_trans_lut_tex_ && sky_ms_lut_tex_;
        const bool need_aerial_atmo = (aerial_dirty || need_static_atmo) && sky_atmo_rs_ && sky_aerial_pso_ &&
                                      sky_trans_lut_tex_ && sky_ms_lut_tex_ && sky_aerial_lut_tex_;
        if ((!brdf_lut_baked_ && brdf_lut_pso_ && brdf_lut_rs_ && brdf_lut_tex_) ||
            need_static_atmo || need_aerial_atmo ||
            (ibl_dirty && sky_bake_pso_ && sky_prefilter_pso_ && sky_ibl_rs_ && sky_ibl_cube_tex_ && sky_ibl_src_cube_ && ibl_cb_)) {
            const int ts_ibl = tsBegin("SkyIBL_Prefilter");
            if (!brdf_lut_baked_ && brdf_lut_pso_ && brdf_lut_rs_ && brdf_lut_tex_) {
                auto bToUav = MakeTransition(brdf_lut_tex_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &bToUav);
                cmd_list_->SetComputeRootSignature(brdf_lut_rs_.Get());
                cmd_list_->SetPipelineState(brdf_lut_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(0, srvGpuHandle(brdf_uav_index_));
                cmd_list_->Dispatch(8u, 8u, 1u);
                auto bToPsr = MakeTransition(brdf_lut_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &bToPsr);
                brdf_lut_baked_ = true;
            }
            constexpr D3D12_RESOURCE_STATES kAtmoSrvState =
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            if (need_static_atmo) {
                // Individual 1-descriptor tables (1=t71, 2=t72, 3=u44, 4=u45, 5=u46) prevent any SRV/UAV state conflict!
                cmd_list_->SetComputeRootSignature(sky_atmo_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                auto trUav = MakeTransition(sky_trans_lut_tex_.Get(), kAtmoSrvState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &trUav);
                cmd_list_->SetPipelineState(sky_trans_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(3, srvGpuHandle(sky_atmo_uav_base_ + 0u));
                cmd_list_->Dispatch(32u, 8u, 1u);
                D3D12_RESOURCE_BARRIER trToMs[2] = {
                    MakeTransition(sky_trans_lut_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kAtmoSrvState),
                    MakeTransition(sky_ms_lut_tex_.Get(), kAtmoSrvState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                };
                cmd_list_->ResourceBarrier(2, trToMs);
                cmd_list_->SetPipelineState(sky_ms_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(1, srvGpuHandle(sky_atmo_srv_base_ + 0u));
                cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(sky_atmo_uav_base_ + 1u));
                cmd_list_->Dispatch(4u, 4u, 1u);
                auto msSrv = MakeTransition(sky_ms_lut_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kAtmoSrvState);
                cmd_list_->ResourceBarrier(1, &msSrv);
                sky_atmo_static_luts_baked_ = true;
                ibl_dirty = true;
            }
            if (need_aerial_atmo) {
                cmd_list_->SetComputeRootSignature(sky_atmo_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                auto arUav = MakeTransition(sky_aerial_lut_tex_.Get(), kAtmoSrvState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &arUav);
                cmd_list_->SetPipelineState(sky_aerial_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(1, srvGpuHandle(sky_atmo_srv_base_ + 0u));
                cmd_list_->SetComputeRootDescriptorTable(2, srvGpuHandle(sky_atmo_srv_base_ + 1u));
                cmd_list_->SetComputeRootDescriptorTable(5, srvGpuHandle(sky_atmo_uav_base_ + 2u));
                cmd_list_->Dispatch(8u, 8u, 8u);
                auto arSrv = MakeTransition(sky_aerial_lut_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kAtmoSrvState);
                cmd_list_->ResourceBarrier(1, &arSrv);
                std::memcpy(last_aerial_sun_dir_, frame.sun_dir, sizeof(last_aerial_sun_dir_));
                std::memcpy(last_aerial_sun_color_, frame.sun_color, sizeof(last_aerial_sun_color_));
                std::memcpy(last_aerial_sky_color_, frame.sky_color, sizeof(last_aerial_sky_color_));
                std::memcpy(last_aerial_cam_pos_, frame.camera_pos, sizeof(last_aerial_cam_pos_));
                std::memcpy(last_aerial_inv_vp_, frame.inv_view_proj.m, sizeof(last_aerial_inv_vp_));
                sky_aerial_lut_valid_ = true;
            }
            if (ibl_dirty && sky_bake_pso_ && sky_prefilter_pso_ && sky_ibl_rs_ && sky_ibl_cube_tex_ && sky_ibl_src_cube_ && ibl_cb_) {
                cmd_list_->SetComputeRootSignature(sky_ibl_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                auto srcToUav = MakeTransition(sky_ibl_src_cube_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &srcToUav);
                cmd_list_->SetPipelineState(sky_bake_pso_.Get());
                cmd_list_->SetComputeRootConstantBufferView(1, ibl_cb_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(3, srvGpuHandle(ibl_src_uav_index_));
                cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(sky_atmo_srv_base_));
                cmd_list_->Dispatch(8u, 8u, 6u);
                auto srcToNpsr = MakeTransition(sky_ibl_src_cube_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd_list_->ResourceBarrier(1, &srcToNpsr);

                // Copy baked mip 0 into sky_ibl_cube_tex_ mip 0 (6 slices)
                constexpr D3D12_RESOURCE_STATES kIblSrvState =
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                D3D12_RESOURCE_BARRIER m0ToCopy[6]{};
                for (UINT f = 0; f < 6u; ++f) {
                    m0ToCopy[f] = MakeSubresTransition(sky_ibl_cube_tex_.Get(), f * 5u, kIblSrvState, D3D12_RESOURCE_STATE_COPY_DEST);
                }
                cmd_list_->ResourceBarrier(6, m0ToCopy);
                for (UINT f = 0; f < 6u; ++f) {
                    D3D12_TEXTURE_COPY_LOCATION srcLoc{sky_ibl_src_cube_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                    srcLoc.SubresourceIndex = f;
                    D3D12_TEXTURE_COPY_LOCATION dstLoc{sky_ibl_cube_tex_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                    dstLoc.SubresourceIndex = f * 5u;
                    cmd_list_->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
                }
                D3D12_RESOURCE_BARRIER m0ToPsr[6]{};
                for (UINT f = 0; f < 6u; ++f) {
                    m0ToPsr[f] = MakeSubresTransition(sky_ibl_cube_tex_.Get(), f * 5u, D3D12_RESOURCE_STATE_COPY_DEST, kIblSrvState);
                }
                cmd_list_->ResourceBarrier(6, m0ToPsr);

                // Prefilter mips 1..4 from separate sky_ibl_src_cube_ (zero subresource aliasing!)
                D3D12_RESOURCE_BARRIER mipToUav[24]{};
                UINT nb = 0u;
                for (UINT m = 1; m < 5u; ++m) {
                    for (UINT f = 0; f < 6u; ++f) {
                        mipToUav[nb++] = MakeSubresTransition(sky_ibl_cube_tex_.Get(), m + f * 5u, kIblSrvState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    }
                }
                cmd_list_->ResourceBarrier(nb, mipToUav);
                cmd_list_->SetPipelineState(sky_prefilter_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(2, srvGpuHandle(ibl_src_srv_index_));
                for (UINT m = 1; m < 5u; ++m) {
                    UINT dim = std::max(1u, 64u >> m);
                    UINT gxy = std::max(1u, (dim + 7u) / 8u);
                    cmd_list_->SetComputeRootConstantBufferView(1, ibl_cb_->GetGPUVirtualAddress() + static_cast<UINT64>(m) * 256u);
                    cmd_list_->SetComputeRootDescriptorTable(3, srvGpuHandle(ibl_mip_uav_indices_[m]));
                    cmd_list_->Dispatch(gxy, gxy, 6u);
                }
                D3D12_RESOURCE_BARRIER mipToPsr[24]{};
                nb = 0u;
                for (UINT m = 1; m < 5u; ++m) {
                    for (UINT f = 0; f < 6u; ++f) {
                        mipToPsr[nb++] = MakeSubresTransition(sky_ibl_cube_tex_.Get(), m + f * 5u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kIblSrvState);
                    }
                }
                cmd_list_->ResourceBarrier(nb, mipToPsr);
                auto srcBack = MakeTransition(sky_ibl_src_cube_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &srcBack);
                std::memcpy(last_ibl_sun_, cur_ibl_sun, sizeof(cur_ibl_sun));
                last_ibl_sun_valid_ = true;
                sky_ibl_valid_ = true;
            }
            tsEnd(ts_ibl);
        }

        // Pass 0: Batched GPU Compute Skinning
        if (!ready_skins.empty()) {
            const int ts_skin = tsBegin("SkinningCompute");
            cmd_list_->SetComputeRootSignature(compute_skin_rs_.Get());
            cmd_list_->SetPipelineState(skin_pso_.Get());
            for (const auto& rs : ready_skins) {
                if (rs.prev_mode == 2u && rs.prev_out_vb) {
                    // Issue #131: Retain previous deformed local vertices (bones + morphs) before overwriting out_vb
                    D3D12_RESOURCE_BARRIER copyPre[2] = {
                        MakeTransition(rs.out_vb, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        MakeTransition(rs.prev_out_vb, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST)
                    };
                    cmd_list_->ResourceBarrier(2, copyPre);
                    cmd_list_->CopyResource(rs.prev_out_vb, rs.out_vb);
                    D3D12_RESOURCE_BARRIER copyPost[2] = {
                        MakeTransition(rs.out_vb, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        MakeTransition(rs.prev_out_vb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER)
                    };
                    cmd_list_->ResourceBarrier(2, copyPost);
                } else {
                    auto toUav = MakeTransition(rs.out_vb, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cmd_list_->ResourceBarrier(1, &toUav);
                }
                SkinParamsCB params{rs.vertex_count, rs.bone_count, rs.dense_delta_count, 0};
                cmd_list_->SetComputeRoot32BitConstants(0, 4, &params, 0);
                cmd_list_->SetComputeRootShaderResourceView(1, rs.base_vb->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(2, rs.bone_buf->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(3, rs.delta_buf->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(4, rs.out_vb->GetGPUVirtualAddress());
                cmd_list_->Dispatch((rs.vertex_count + 255u) / 256u, 1, 1);
                auto toVb = MakeTransition(rs.out_vb, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
                cmd_list_->ResourceBarrier(1, &toVb);
                if (rs.prev_mode == 1u && rs.prev_out_vb && rs.prev_bone_buf) {
                    auto pToUav = MakeTransition(rs.prev_out_vb, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cmd_list_->ResourceBarrier(1, &pToUav);
                    cmd_list_->SetComputeRootShaderResourceView(2, rs.prev_bone_buf->GetGPUVirtualAddress());
                    cmd_list_->SetComputeRootUnorderedAccessView(4, rs.prev_out_vb->GetGPUVirtualAddress());
                    cmd_list_->Dispatch((rs.vertex_count + 255u) / 256u, 1, 1);
                    auto pToVb = MakeTransition(rs.prev_out_vb, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
                    cmd_list_->ResourceBarrier(1, &pToVb);
                }
            }
            tsEnd(ts_skin);
        }

        cmd_list_->SetGraphicsRootSignature(gfx_root_sig_.Get());
        cmd_list_->SetGraphicsRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
        cmd_list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        const uint32_t aaa_flags = static_cast<uint32_t>(frame.jitter_params[3]);
        const bool camera_cut = ((aaa_flags & kRhiAaaFlagCameraCut) != 0u);
        bool cam_stationary = !camera_cut;
        if (cam_stationary) {
            for (int k = 0; k < 16; ++k) {
                if (std::fabs(frame.view_proj.m[k] - frame.prev_view_proj.m[k]) > 1e-5f) {
                    cam_stationary = false;
                    break;
                }
            }
        }

        // Order-independent, deduplicated per-caster 64-bit hash (immune to camera-distance sort & multi-section split/collapse)
        auto splitMix64 = [](uint64_t x) -> uint64_t {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        auto foldDedupKeys = [&](std::vector<uint64_t>& keys) -> uint64_t {
            if (keys.empty()) return splitMix64(0u);
            std::sort(keys.begin(), keys.end());
            auto last = std::unique(keys.begin(), keys.end());
            uint64_t xor_acc = 0u, sum_acc = 0u, cnt_acc = 0u;
            for (auto it = keys.begin(); it != last; ++it) {
                const uint64_t ch = *it;
                xor_acc ^= ch;
                sum_acc += ch;
                ++cnt_acc;
            }
            return splitMix64(xor_acc ^ (sum_acc * 0x9e3779b97f4a7c15ULL) ^ cnt_acc);
        };
        auto hashShadowCasterItem = [&](const RenderDrawItem& item) -> uint64_t {
            uint64_t h = splitMix64(static_cast<uint64_t>(std::hash<Uuid7>{}(item.mesh_id)) ^
                                    (static_cast<uint64_t>(item.geometry_revision) * 0x9e3779b97f4a7c15ULL));
            if (item.masked) {
                h = splitMix64(h ^ ((static_cast<uint64_t>(item.first_index) << 32) | item.index_count));
            }
            if (auto mit = mesh_cache_.find(item.mesh_id); mit != mesh_cache_.end()) {
                h = splitMix64(h ^ mit->second.deform_revision);
                h = splitMix64(h ^ mit->second.bound_asset_revision);
                h = splitMix64(h ^ ((static_cast<uint64_t>(mit->second.vertex_count) << 32) | mit->second.index_count));
            }
            uint64_t mwords[8];
            std::memcpy(mwords, item.uniforms.model.m, sizeof(mwords));
            for (int w = 0; w < 8; ++w) h = splitMix64(h ^ mwords[w]);
            uint32_t clip_bits = 0u;
            std::memcpy(&clip_bits, &item.opacity_mask_clip, sizeof(clip_bits));
            h = splitMix64(h ^ ((static_cast<uint64_t>(item.masked ? 1u : 0u) << 32) | clip_bits));
            if (item.masked) {
                const Uuid7 tex_id = item.custom_texture_ids[0].IsValid() ? item.custom_texture_ids[0] : item.texture_id;
                h = splitMix64(h ^ static_cast<uint64_t>(std::hash<Uuid7>{}(tex_id)));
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
        dedup_small_keys_.reserve(draws.size() / 4u + 16u);

        // Pass 1: 3-Cascade Directional CSM Shadow Pass (Metal-parity cam_stationary + min_offscreen_r caching, zero heap allocs)
        constexpr D3D12_RESOURCE_STATES kShadowSrvState =
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        int ts_csm = -1;
        if (frame.shadow_params[0] > 0.5f && shadow_arr_tex_ && shadow_pso_) {
            const bool force_all_csm = (draws.size() <= 64u) || !skin_dispatches.empty();
            bool csm_dirty[3] = {false, false, false};
            uint64_t csm_sigs[3] = {0u, 0u, 0u};
            uint64_t csm_small_sigs[3] = {0u, 0u, 0u};
            bool any_csm_dirty = false;
            for (uint32_t ci = 0; ci < 3u; ++ci) {
                const float min_offscreen_r = (ci == 0u) ? 15.f : ((ci == 1u) ? 40.f : 120.f);
                const float* cm = frame.cascade_view_proj[ci].m;
                const float inv_c_ext = 1.0f / std::max(frame.cascade_splits[ci], 100.f);
                bool any_moved = false;
                dedup_caster_keys_.clear();
                if (cam_stationary) dedup_small_keys_.clear();
                for (size_t i = 0; i < draws.size(); ++i) {
                    const auto& d = draws[i];
                    if (d.translucent || !d.cast_shadow || !d.in_shadow_range) continue;
                    if (ci == 1u && d.bound_radius > 0.f && d.bound_radius < 25.f) continue;
                    if (ci == 2u && d.bound_radius > 0.f && d.bound_radius < 120.f) continue;
                    if (d.bound_radius > 0.f) {
                        const float cx = cm[0]*d.bound_origin[0] + cm[4]*d.bound_origin[1] + cm[8]*d.bound_origin[2] + cm[12];
                        const float cy = cm[1]*d.bound_origin[0] + cm[5]*d.bound_origin[1] + cm[9]*d.bound_origin[2] + cm[13];
                        const float r_ndc = d.bound_radius * inv_c_ext + 0.05f;
                        if (std::fabs(cx) > 1.0f + r_ndc || std::fabs(cy) > 1.0f + r_ndc) continue;
                    }
                    if (d.has_prev_model || d.has_skinned_prev_pos) any_moved = true;
                    const bool is_inst = (d.instance_models != nullptr && d.instance_count > 1u);
                    if (!is_inst && d.bound_radius > 0.f && d.bound_radius < min_offscreen_r) {
                        if (cam_stationary) dedup_small_keys_.push_back(hashShadowCasterItem(d));
                    } else {
                        dedup_caster_keys_.push_back(hashShadowCasterItem(d));
                    }
                }
                csm_sigs[ci] = foldDedupKeys(dedup_caster_keys_);
                csm_small_sigs[ci] = cam_stationary ? foldDedupKeys(dedup_small_keys_) : csm_small_cache_sig_[ci];
                const bool vp_same = csm_valid_[ci] &&
                                     (std::memcmp(&last_csm_vp_[ci], &frame.cascade_view_proj[ci], sizeof(GpuMat4)) == 0);
                const bool small_dirty = cam_stationary && (csm_small_cache_sig_[ci] != csm_small_sigs[ci]);
                csm_dirty[ci] = force_all_csm || !vp_same || any_moved || small_dirty || (csm_cache_sig_[ci] != csm_sigs[ci]);
                any_csm_dirty = any_csm_dirty || csm_dirty[ci];
            }
            if (any_csm_dirty) {
                ts_csm = tsBegin("ShadowCSM_3Cascade");
                auto toDepth = MakeTransition(shadow_arr_tex_.Get(), kShadowSrvState, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                cmd_list_->ResourceBarrier(1, &toDepth);

                D3D12_VIEWPORT svp{0.f, 0.f, 2048.f, 2048.f, 0.f, 1.f};
                D3D12_RECT ssc{0, 0, 2048, 2048};
                cmd_list_->RSSetViewports(1, &svp);
                cmd_list_->RSSetScissorRects(1, &ssc);

                for (uint32_t cidx = 0; cidx < 3u; ++cidx) {
                    if (!csm_dirty[cidx]) continue;
                    D3D12_CPU_DESCRIPTOR_HANDLE sdsv = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
                    sdsv.ptr += static_cast<SIZE_T>(1u + cidx) * dsv_step_;
                    cmd_list_->OMSetRenderTargets(0, nullptr, FALSE, &sdsv);
                    cmd_list_->ClearDepthStencilView(sdsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                    uint32_t ccb[4] = {cidx, 0u, 0u, 0u};
                    cmd_list_->SetGraphicsRoot32BitConstants(2, 4, ccb, 0);

                    ID3D12PipelineState* cur_shadow_pso = nullptr;
                    const float* cm = frame.cascade_view_proj[cidx].m;
                    const float inv_c_ext = 1.0f / std::max(frame.cascade_splits[cidx], 100.f);
                    for (size_t i = 0; i < draws.size(); ++i) {
                        const auto& d = draws[i];
                        if (d.translucent || !d.cast_shadow || !d.in_shadow_range) continue;
                        if (cidx == 1u && d.bound_radius > 0.f && d.bound_radius < 25.f) continue;
                        if (cidx == 2u && d.bound_radius > 0.f && d.bound_radius < 120.f) continue;
                        if (d.bound_radius > 0.f) {
                            const float cx = cm[0]*d.bound_origin[0] + cm[4]*d.bound_origin[1] + cm[8]*d.bound_origin[2] + cm[12];
                            const float cy = cm[1]*d.bound_origin[0] + cm[5]*d.bound_origin[1] + cm[9]*d.bound_origin[2] + cm[13];
                            const float r_ndc = d.bound_radius * inv_c_ext + 0.05f;
                            if (std::fabs(cx) > 1.0f + r_ndc || std::fabs(cy) > 1.0f + r_ndc) continue;
                        }
                        auto it = mesh_cache_.find(d.mesh_id);
                        if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) continue;

                        const bool use_masked = (d.masked || d.uniforms.extra_params[0] > 0.001f) && shadow_masked_pso_ != nullptr;
                        ID3D12PipelineState* want_shadow_pso = use_masked ? shadow_masked_pso_.Get() : shadow_pso_.Get();
                        if (want_shadow_pso != cur_shadow_pso) {
                            cmd_list_->SetPipelineState(want_shadow_pso);
                            cur_shadow_pso = want_shadow_pso;
                        }
                        if (use_masked) {
                            cmd_list_->SetGraphicsRootDescriptorTable(3, srvGpuHandle(scratch_draw_albedo_srv_[i]));
                        }

                        D3D12_VERTEX_BUFFER_VIEW vbv{it->second.vb->GetGPUVirtualAddress(),
                                                     static_cast<UINT>(sizeof(GpuVertex) * it->second.vertex_count),
                                                     static_cast<UINT>(sizeof(GpuVertex))};
                        D3D12_INDEX_BUFFER_VIEW ibv{it->second.ib->GetGPUVirtualAddress(),
                                                    static_cast<UINT>(it->second.index_stride * it->second.index_count),
                                                    it->second.index_format};
                        cmd_list_->IASetVertexBuffers(0, 1, &vbv);
                        cmd_list_->IASetIndexBuffer(&ibv);
                        cmd_list_->SetGraphicsRootConstantBufferView(1, draw_cb_ring_s->GetGPUVirtualAddress() + i * draw_stride);

                        uint32_t icount = (d.index_count > 0 && d.first_index + d.index_count <= it->second.index_count)
                            ? d.index_count : it->second.index_count;
                        uint32_t fidx = (d.first_index + icount <= it->second.index_count) ? d.first_index : 0u;
                        cmd_list_->DrawIndexedInstanced(icount, 1, fidx, 0, 0);
                    }
                    last_csm_vp_[cidx] = frame.cascade_view_proj[cidx];
                    csm_cache_sig_[cidx] = csm_sigs[cidx];
                    if (cam_stationary) csm_small_cache_sig_[cidx] = csm_small_sigs[cidx];
                    csm_valid_[cidx] = true;
                }
                auto toSrv = MakeTransition(shadow_arr_tex_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, kShadowSrvState);
                cmd_list_->ResourceBarrier(1, &toSrv);
                tsEnd(ts_csm);
            }
        }

        // Pass 1b: Omnidirectional Point Light Shadow Cubemap Array (lazy 512x512x24 VRAM #156 + lazy PSOs #146 + per-slot pt_face_cb_ #157)
        const uint32_t pt_shadow_cnt = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, point_shadow_info_.near_far_cnt[2])), 4u);
        if (pt_shadow_cnt > 0u && !draws.empty()) {
            EnsurePointShadowResources();
            EnsurePointShadowPipelines();
        }
        if (pt_shadow_cnt > 0u && point_shadow_allocated_512_ && point_shadow_cube_tex_ && point_shadow_pso_ && !draws.empty()) {
            const bool force_all_pt = (draws.size() <= 64u) || !skin_dispatches.empty();
            uint64_t slot_sigs[4] = {0u, 0u, 0u, 0u};
            bool slot_dirty[4] = {false, false, false, false};
            bool any_dirty = false;
            for (uint32_t s = 0; s < pt_shadow_cnt; ++s) {
                const float lx = point_shadow_info_.pos_radius[s][0];
                const float ly = point_shadow_info_.pos_radius[s][1];
                const float lz = point_shadow_info_.pos_radius[s][2];
                const float lr = point_shadow_info_.pos_radius[s][3];
                const bool pos_same = pt_shadow_valid_[s] &&
                                      (std::memcmp(last_pt_shadow_pos_radius_[s], point_shadow_info_.pos_radius[s], sizeof(float) * 4u) == 0);
                // During camera motion with static scene & unchanged light slot, skip full caster re-hashing/thrash
                if (!force_all_pt && pos_same && !cam_stationary && !any_moved_draw) {
                    slot_sigs[s] = pt_shadow_slot_sig_[s];
                    slot_dirty[s] = false;
                    continue;
                }
                bool any_moved = false;
                dedup_caster_keys_.clear();
                for (size_t i = 0; i < draws.size(); ++i) {
                    const auto& d = draws[i];
                    if (d.translucent || !d.cast_shadow) continue;
                    if (!force_all_pt && d.bound_radius > 0.f && d.bound_radius < 15.f) continue;
                    if (lr > 0.f && d.bound_radius > 0.f) {
                        const float dx = d.bound_origin[0] - lx;
                        const float dy = d.bound_origin[1] - ly;
                        const float dz = d.bound_origin[2] - lz;
                        const float max_r = lr + d.bound_radius;
                        if (dx * dx + dy * dy + dz * dz > max_r * max_r) continue;
                    }
                    if (d.has_prev_model || d.has_skinned_prev_pos) any_moved = true;
                    dedup_caster_keys_.push_back(hashShadowCasterItem(d));
                }
                slot_sigs[s] = foldDedupKeys(dedup_caster_keys_);
                slot_dirty[s] = force_all_pt || !pos_same || any_moved || (pt_shadow_slot_sig_[s] != slot_sigs[s]);
                any_dirty = any_dirty || slot_dirty[s];
            }
            if (any_dirty) {
                int ts_pt = tsBegin("PointShadows");
                const size_t face_stride = 256u;
                if (!pt_face_cb_s) {
                    auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
                    auto frd = MakeBufferDesc(face_stride * 24u);
                    device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &frd,
                                                     D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&pt_face_cb_s));
                }
                if (pt_face_cb_s) {
                    uint8_t* fp = nullptr;
                    if (SUCCEEDED(pt_face_cb_s->Map(0, nullptr, reinterpret_cast<void**>(&fp))) && fp) {
                        for (uint32_t s = 0; s < pt_shadow_cnt; ++s) {
                            if (!slot_dirty[s]) continue;
                            for (uint32_t f = 0; f < 6u; ++f) {
                                std::memcpy(fp + static_cast<size_t>(s * 6u + f) * face_stride,
                                            &point_shadow_mats_.face_vp[s][f], sizeof(GpuMat4));
                            }
                        }
                        pt_face_cb_s->Unmap(0, nullptr);
                    }
                    auto toDepth = MakeTransition(point_shadow_cube_tex_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                    cmd_list_->ResourceBarrier(1, &toDepth);
                    D3D12_VIEWPORT pvp{0.f, 0.f, 512.f, 512.f, 0.f, 1.f};
                    D3D12_RECT psc{0, 0, 512, 512};
                    cmd_list_->RSSetViewports(1, &pvp);
                    cmd_list_->RSSetScissorRects(1, &psc);
                    ID3D12PipelineState* cur_pt_pso = nullptr;
                    struct PtSlotDraw {
                        size_t draw_idx;
                        const CachedDX12Mesh* mesh;
                        uint32_t asrv;
                        bool use_masked;
                    };
                    std::vector<PtSlotDraw> slot_draws;
                    slot_draws.reserve(draws.size());
                    for (uint32_t s = 0; s < pt_shadow_cnt; ++s) {
                        if (!slot_dirty[s]) continue;
                        const float lx = point_shadow_info_.pos_radius[s][0];
                        const float ly = point_shadow_info_.pos_radius[s][1];
                        const float lz = point_shadow_info_.pos_radius[s][2];
                        const float lr = point_shadow_info_.pos_radius[s][3];
                        slot_draws.clear();
                        for (size_t i = 0; i < draws.size(); ++i) {
                            const auto& d = draws[i];
                            if (d.translucent || !d.cast_shadow) continue;
                            auto it = mesh_cache_.find(d.mesh_id);
                            if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) continue;
                            if (lr > 0.f && d.bound_radius > 0.f) {
                                const float dx = d.bound_origin[0] - lx;
                                const float dy = d.bound_origin[1] - ly;
                                const float dz = d.bound_origin[2] - lz;
                                const float max_r = lr + d.bound_radius;
                                if (dx * dx + dy * dy + dz * dz > max_r * max_r) continue;
                            }
                            if (!force_all_pt && d.bound_radius > 0.f && d.bound_radius < 15.f) continue;
                            const bool use_masked = (d.masked || d.uniforms.extra_params[0] > 0.001f) && point_shadow_masked_pso_ != nullptr;
                            uint32_t asrv = white_srv_index_;
                            if (use_masked) {
                                const Uuid7 tex_id = d.custom_texture_ids[0].IsValid() ? d.custom_texture_ids[0] : d.texture_id;
                                if (tex_id.IsValid()) { auto tit = texture_cache_.find(tex_id); if (tit != texture_cache_.end()) asrv = tit->second.srv_index; }
                            }
                            slot_draws.push_back({i, &it->second, asrv, use_masked});
                        }
                        for (uint32_t f = 0; f < 6u; ++f) {
                            // 6-plane perspective frustum extraction for cubemap face f
                            float face_planes[6][4]{};
                            {
                                const float* fm = point_shadow_mats_.face_vp[s][f].m;
                                auto setFPlane = [&](int p, float a, float b, float c, float d) {
                                    const float inv = 1.0f / std::max(std::sqrt(a * a + b * b + c * c), 1e-6f);
                                    face_planes[p][0] = a * inv; face_planes[p][1] = b * inv;
                                    face_planes[p][2] = c * inv; face_planes[p][3] = d * inv;
                                };
                                setFPlane(0, fm[3] + fm[0], fm[7] + fm[4], fm[11] + fm[8],  fm[15] + fm[12]);
                                setFPlane(1, fm[3] - fm[0], fm[7] - fm[4], fm[11] - fm[8],  fm[15] - fm[12]);
                                setFPlane(2, fm[3] + fm[1], fm[7] + fm[5], fm[11] + fm[9],  fm[15] + fm[13]);
                                setFPlane(3, fm[3] - fm[1], fm[7] - fm[5], fm[11] - fm[9],  fm[15] - fm[13]);
                                setFPlane(4, fm[2],         fm[6],         fm[10],          fm[14]);
                                setFPlane(5, fm[3] - fm[2], fm[7] - fm[6], fm[11] - fm[10], fm[15] - fm[14]);
                            }
                            const uint32_t fi = s * 6u + f;
                            D3D12_CPU_DESCRIPTOR_HANDLE pdsv = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
                            pdsv.ptr += static_cast<SIZE_T>(4u + fi) * dsv_step_;
                            cmd_list_->OMSetRenderTargets(0, nullptr, FALSE, &pdsv);
                            cmd_list_->ClearDepthStencilView(pdsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                            cmd_list_->SetGraphicsRootConstantBufferView(17, pt_face_cb_s->GetGPUVirtualAddress() + static_cast<size_t>(fi) * face_stride);
                            for (const auto& sd : slot_draws) {
                                const auto& d = draws[sd.draw_idx];
                                if (d.bound_radius > 0.f) {
                                    bool culled = false;
                                    for (int p = 0; p < 6; ++p) {
                                        const float dist = face_planes[p][0] * d.bound_origin[0] +
                                                           face_planes[p][1] * d.bound_origin[1] +
                                                           face_planes[p][2] * d.bound_origin[2] + face_planes[p][3];
                                        if (dist < -d.bound_radius) { culled = true; break; }
                                    }
                                    if (culled) continue;
                                }
                                const CachedDX12Mesh& cm = *sd.mesh;
                                ID3D12PipelineState* want_pt_pso = sd.use_masked ? point_shadow_masked_pso_.Get() : point_shadow_pso_.Get();
                                if (want_pt_pso != cur_pt_pso) { cmd_list_->SetPipelineState(want_pt_pso); cur_pt_pso = want_pt_pso; }
                                if (sd.use_masked) {
                                    cmd_list_->SetGraphicsRootDescriptorTable(3, srvGpuHandle(sd.asrv));
                                }
                                D3D12_VERTEX_BUFFER_VIEW vbv{cm.vb->GetGPUVirtualAddress(),
                                                             static_cast<UINT>(sizeof(GpuVertex) * cm.vertex_count),
                                                             static_cast<UINT>(sizeof(GpuVertex))};
                                D3D12_INDEX_BUFFER_VIEW ibv{cm.ib->GetGPUVirtualAddress(),
                                                            static_cast<UINT>(cm.index_stride * cm.index_count),
                                                            cm.index_format};
                                cmd_list_->IASetVertexBuffers(0, 1, &vbv);
                                cmd_list_->IASetIndexBuffer(&ibv);
                                cmd_list_->SetGraphicsRootConstantBufferView(1, draw_cb_ring_s->GetGPUVirtualAddress() + sd.draw_idx * draw_stride);
                                uint32_t icount = (d.index_count > 0 && d.first_index + d.index_count <= cm.index_count)
                                    ? d.index_count : cm.index_count;
                                uint32_t fidx = (d.first_index + icount <= cm.index_count) ? d.first_index : 0u;
                                cmd_list_->DrawIndexedInstanced(icount, 1, fidx, 0, 0);
                            }
                        }
                        std::memcpy(last_pt_shadow_pos_radius_[s], point_shadow_info_.pos_radius[s], sizeof(float) * 4u);
                        pt_shadow_slot_sig_[s] = slot_sigs[s];
                        pt_shadow_valid_[s] = true;
                    }
                    auto toSrv = MakeTransition(point_shadow_cube_tex_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    cmd_list_->ResourceBarrier(1, &toSrv);
                }
                tsEnd(ts_pt);
            }
        }

        // Pass 1c: 16K Virtual Shadow Maps (lazy 67.1 MB atlas #156 + lazy PSOs #146 + non-blocking per-slot readback #157)
        const bool want_vsm = ((aaa_flags & 2048u) != 0u) && (frame.shadow_params[0] > 0.5f);
        if (want_vsm) {
            EnsureVsmResources();
            EnsureVsmMarkPipeline();
            EnsurePointShadowPipelines();
        }
        const bool run_vsm = want_vsm &&
                             vsm_physical_atlas_ && vsm_page_table_tex_ && vsm_pt_staging_s && vsm_page_req_buf_ && vsm_page_req_rb_s &&
                             vsm_cb_s && vsm_page_vp_cb_s && vsm_mark_rs_ && vsm_mark_pso_ && point_shadow_pso_;
        bool vsm_invalidated_this_frame = false;
        if (run_vsm && (cam_stationary || any_moved_draw || !skin_dispatches.empty() || !vsm_caster_baseline_valid_)) {
            // Issue #133 & #144: Track dynamic shadow casters and invalidate affected VSM regions immediately.
            // During camera motion, only invalidate on actual transform/deform changes (never on static props entering/leaving frustum).
            std::unordered_map<VsmCasterKeyDX12, VsmCasterRecordDX12, VsmCasterKeyDX12Hash> cur_casters;
            cur_casters.reserve(draws.size());
            std::unordered_map<VsmCasterKeyDX12, uint32_t, VsmCasterKeyDX12Hash> dup_ordinals;
            for (const auto& item : draws) {
                if (item.translucent || !item.cast_shadow || !item.in_shadow_range) continue;
                auto mit = mesh_cache_.find(item.mesh_id);
                if (mit == mesh_cache_.end() || !mit->second.vb || !mit->second.ib) continue;
                const auto& cm = mit->second;
                VsmCasterKeyDX12 base_key{item.actor_pick_id, item.mesh_id, item.first_index, item.index_count, 0u};
                base_key.ordinal = dup_ordinals[base_key]++;
                uint64_t ch = 14695981039346656037ULL;
                auto mixC = [&](uint64_t v) { ch ^= v; ch *= 1099511628211ULL; };
                uint64_t mw[8];
                std::memcpy(mw, item.uniforms.model.m, sizeof(mw));
                for (int w = 0; w < 8; ++w) mixC(mw[w]);
                mixC(item.geometry_revision);
                mixC(cm.deform_revision);
                mixC(cm.bound_asset_revision);
                mixC((static_cast<uint64_t>(cm.vertex_count) << 32) | cm.index_count);
                uint32_t clip_bits = 0;
                std::memcpy(&clip_bits, &item.opacity_mask_clip, sizeof(clip_bits));
                mixC((static_cast<uint64_t>(item.masked ? 1u : 0u) << 32) | clip_bits);
                mixC(static_cast<uint64_t>(item.instance_count));
                VsmCasterRecordDX12 rec{};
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
                        for (int w = 0; w < 8; ++w) { mixC(imw[w]); ih ^= imw[w]; ih *= 1099511628211ULL; }
                        FBox ibb = TransformLocalBoxDX12(cm.local_bounds, item.instance_models[ii]);
                        if (!ibb.IsValid) {
                            const FVector p(item.instance_models[ii].m[12], item.instance_models[ii].m[13], item.instance_models[ii].m[14]);
                            const double r = (item.bound_radius > 0.f) ? static_cast<double>(item.bound_radius) : 100.0;
                            ibb = FBox(p - FVector(r, r, r), p + FVector(r, r, r));
                        }
                        ExpandBoxPointDX12(rec.world_bounds, ibb.Min);
                        ExpandBoxPointDX12(rec.world_bounds, ibb.Max);
                        if (track_per_inst) { rec.instance_bounds.push_back(ibb); rec.instance_hashes.push_back(ih); }
                    }
                } else {
                    FBox wb = TransformLocalBoxDX12(cm.local_bounds, item.uniforms.model);
                    if (item.bound_radius > 0.0f && (!wb.IsValid || cm.is_skinned_inst)) {
                        const FVector o(item.bound_origin[0], item.bound_origin[1], item.bound_origin[2]);
                        const double r = static_cast<double>(item.bound_radius);
                        ExpandBoxPointDX12(wb, o - FVector(r, r, r));
                        ExpandBoxPointDX12(wb, o + FVector(r, r, r));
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
            if (vsm_caster_baseline_valid_) {
                const uint64_t inv_before = vsm_.GetStats().total_invalidations;
                const bool inv_membership = cam_stationary && prev_cam_stationary_;
                if (inv_membership) {
                    for (const auto& [k, prev] : vsm_caster_cache_) {
                        if (cur_casters.find(k) == cur_casters.end()) {
                            if (!prev.instance_bounds.empty()) {
                                for (const auto& ibb : prev.instance_bounds) vsm_.InvalidateRegion(ibb);
                            } else {
                                vsm_.InvalidateRegion(prev.world_bounds);
                            }
                        }
                    }
                }
                for (const auto& [k, cur] : cur_casters) {
                    auto pit = vsm_caster_cache_.find(k);
                    if (pit == vsm_caster_cache_.end()) {
                        if (inv_membership) {
                            if (!cur.instance_bounds.empty()) {
                                for (const auto& ibb : cur.instance_bounds) vsm_.InvalidateRegion(ibb);
                            } else {
                                vsm_.InvalidateRegion(cur.world_bounds);
                            }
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
                            for (size_t ii = nmin; ii < prev.instance_bounds.size(); ++ii) vsm_.InvalidateRegion(prev.instance_bounds[ii]);
                            for (size_t ii = nmin; ii < cur.instance_bounds.size(); ++ii) vsm_.InvalidateRegion(cur.instance_bounds[ii]);
                        } else {
                            vsm_.InvalidateRegion(prev.world_bounds);
                            vsm_.InvalidateRegion(cur.world_bounds);
                        }
                    }
                }
                vsm_invalidated_this_frame = (vsm_.GetStats().total_invalidations > inv_before);
                if (vsm_invalidated_this_frame) {
                    const auto& pt_dirty = vsm_.GetPageTableRef();
                    for (uint32_t i = 0u; i < static_cast<uint32_t>(pt_dirty.size()); ++i) {
                        const uint32_t e = pt_dirty[i];
                        if (FVioVirtualShadowMap::IsPageResident(e) && FVioVirtualShadowMap::IsPageDirty(e)) {
                            const uint32_t phys_slot = FVioVirtualShadowMap::UnpackPhysY(e) * FVioVirtualShadowMap::kPhysicalPagesPerAxis +
                                                       FVioVirtualShadowMap::UnpackPhysX(e);
                            if (phys_slot < FVioVirtualShadowMap::kMaxPhysicalPages) vsm_phys_rendered_[phys_slot] = 0u;
                        }
                    }
                }
            }
            vsm_caster_cache_ = std::move(cur_casters);
            vsm_caster_baseline_valid_ = true;
        }
        prev_cam_stationary_ = cam_stationary;
        const bool vsm_mark_tick = run_vsm && ((cur_frame == 0u) || ((cur_frame & 3u) == 0u) || camera_cut || vsm_invalidated_this_frame);
        const bool vsm_work_tick = vsm_mark_tick || (run_vsm && vsm_has_unrendered_);
        uint32_t vsm_sub_cnt = 0u, vsm_cul_cnt = 0u;
        if (vsm_work_tick && !draws.empty()) {
            const int ts_vsm = tsBegin("VSM_RasterPages");
            bool clipmaps_changed = (cur_frame == 0u);
            std::vector<FVioVsmDirtyPage> dirty_pages;
            const uint32_t max_pages = (cur_frame == 0u || camera_cut) ? 16u : 5u;
            if (vsm_mark_tick) {
                vsm_reqs_.assign(65536u, 0u);
                // Issue #157: Read VSM page requests from the most recent ALREADY-COMPLETED readback slot (ZERO WaitForGpu stall!)
                uint32_t rb_read_slot = UINT_MAX;
                const uint64_t completed_v = fence_ ? fence_->GetCompletedValue() : fence_val_;
                if (vsm_last_written_slot_ < kMaxFramesInFlight &&
                    vsm_req_rb_valid_[vsm_last_written_slot_] &&
                    completed_v >= vsm_req_rb_fence_[vsm_last_written_slot_]) {
                    rb_read_slot = vsm_last_written_slot_;
                } else {
                    for (uint32_t rs = 0; rs < kMaxFramesInFlight; ++rs) {
                        if (vsm_req_rb_valid_[rs] && completed_v >= vsm_req_rb_fence_[rs]) {
                            rb_read_slot = rs;
                            break;
                        }
                    }
                }
                if (rb_read_slot < kMaxFramesInFlight && vsm_page_req_rb_[rb_read_slot]) {
                    uint32_t* rp = nullptr;
                    if (SUCCEEDED(vsm_page_req_rb_[rb_read_slot]->Map(0, nullptr, reinterpret_cast<void**>(&rp))) && rp) {
                        std::memcpy(vsm_reqs_.data(), rp, 65536u * sizeof(uint32_t));
                        vsm_page_req_rb_[rb_read_slot]->Unmap(0, nullptr);
                    }
                } else {
                    // Seed center 4x4 pages on clipmap 0 & 1 for frame 0
                    for (uint32_t lv = 0u; lv < 2u; ++lv) {
                        for (uint32_t py = 62u; py < 66u; ++py)
                            for (uint32_t px = 62u; px < 66u; ++px)
                                vsm_reqs_[FVioVirtualShadowMap::FlatPageIndex(lv, px, py)] = 1u;
                    }
                }
                int64_t prev_ox[4]{}, prev_oy[4]{}, prev_oz[4]{};
                for (uint32_t lv = 0u; lv < 4u; ++lv) {
                    const auto& cm = vsm_.GetClipmap(lv);
                    prev_ox[lv] = cm.page_origin_x;
                    prev_oy[lv] = cm.page_origin_y;
                    prev_oz[lv] = cm.page_origin_z;
                }
                vsm_.UpdateClipmaps(FVector(frame.camera_pos[0], frame.camera_pos[1], frame.camera_pos[2]),
                                    FVector(frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2]));
                for (uint32_t lv = 0u; lv < 4u; ++lv) {
                    const auto& cm = vsm_.GetClipmap(lv);
                    if (cm.page_origin_x != prev_ox[lv] || cm.page_origin_y != prev_oy[lv] || cm.page_origin_z != prev_oz[lv]) {
                        clipmaps_changed = true;
                    }
                }
                const uint32_t effective_page_cap = (cur_frame == 0u || camera_cut) ? 16u : std::min(max_pages, 8u);
                vsm_.ProcessPageRequests(vsm_reqs_, cur_frame + 1u, dirty_pages, effective_page_cap);
                for (const auto& dp : dirty_pages) {
                    const uint32_t slot_p = dp.physical_page_y * FVioVirtualShadowMap::kPhysicalPagesPerAxis + dp.physical_page_x;
                    if (slot_p < FVioVirtualShadowMap::kMaxPhysicalPages) vsm_phys_rendered_[slot_p] = 0u;
                }

                // Cache VSM clipmap CB on CPU so non-mark-tick frames in the other in-flight slot receive up-to-date VPs!
                vsm_cb_cpu_ = VsmClipmapCBData{};
                for (uint32_t lv = 0u; lv < 4u; ++lv) {
                    vsm_cb_cpu_.vp[lv] = vsm_.GetClipmap(lv).view_proj;
                }
                vsm_cb_cpu_.dists[0] = 600.0f; vsm_cb_cpu_.dists[1] = 1900.0f; vsm_cb_cpu_.dists[2] = 6600.0f; vsm_cb_cpu_.dists[3] = 42000.0f;
                vsm_cb_cpu_.atlas[0] = 128.0f; vsm_cb_cpu_.atlas[1] = 32.0f; vsm_cb_cpu_.atlas[2] = 1.0f / 4096.0f; vsm_cb_cpu_.atlas[3] = 0.00008f;
                vsm_cb_cpu_valid_ = true;
                for (uint32_t vs = 0; vs < kMaxFramesInFlight; ++vs) vsm_cb_dirty_[vs] = true;
            }
            if (vsm_cb_dirty_[slot] && vsm_cb_s && vsm_cb_cpu_valid_) {
                void* vp_ptr = nullptr;
                if (SUCCEEDED(vsm_cb_s->Map(0, nullptr, &vp_ptr)) && vp_ptr) {
                    std::memcpy(vp_ptr, &vsm_cb_cpu_, sizeof(vsm_cb_cpu_));
                    vsm_cb_s->Unmap(0, nullptr);
                }
                vsm_cb_dirty_[slot] = false;
            }

            // Scan resident page table entries whose physical tile has not yet been rasterized (scroll-immune, zero 256KB copy!)
            const auto& pt_ref = vsm_.GetPageTableRef();
            vsm_req_unrendered_.clear();
            vsm_other_unrendered_.clear();
            for (uint32_t lv = 0u; lv < FVioVirtualShadowMap::kClipmapLevels; ++lv) {
                for (uint32_t vy = 0u; vy < FVioVirtualShadowMap::kPagesPerAxis; ++vy) {
                    for (uint32_t vx = 0u; vx < FVioVirtualShadowMap::kPagesPerAxis; ++vx) {
                        const uint32_t fi = FVioVirtualShadowMap::FlatPageIndex(lv, vx, vy);
                        const uint32_t e = pt_ref[fi];
                        if (!FVioVirtualShadowMap::IsPageResident(e)) continue;
                        const uint32_t px = FVioVirtualShadowMap::UnpackPhysX(e);
                        const uint32_t py = FVioVirtualShadowMap::UnpackPhysY(e);
                        const uint32_t phys_slot = py * FVioVirtualShadowMap::kPhysicalPagesPerAxis + px;
                        if (phys_slot >= FVioVirtualShadowMap::kMaxPhysicalPages || vsm_phys_rendered_[phys_slot] != 0u) continue;
                        FVioVsmDirtyPage dp{};
                        dp.clipmap_level = lv;
                        dp.virtual_page_x = vx;
                        dp.virtual_page_y = vy;
                        dp.physical_page_x = px;
                        dp.physical_page_y = py;
                        if (FVioVirtualShadowMap::IsPageRequested(e)) vsm_req_unrendered_.push_back(dp);
                        else vsm_other_unrendered_.push_back(dp);
                    }
                }
            }
            const uint32_t total_unrendered = static_cast<uint32_t>(vsm_req_unrendered_.size() + vsm_other_unrendered_.size());
            const uint32_t raster_cap = std::min<uint32_t>(total_unrendered, max_pages);
            std::vector<FVioVsmDirtyPage> batch_pages;
            batch_pages.reserve(raster_cap);
            for (const auto& dp : vsm_req_unrendered_) {
                if (batch_pages.size() >= raster_cap) break;
                batch_pages.push_back(dp);
            }
            for (const auto& dp : vsm_other_unrendered_) {
                if (batch_pages.size() >= raster_cap) break;
                batch_pages.push_back(dp);
            }
            for (auto& pg : batch_pages) {
                pg.page_view_proj = vsm_.ComputePageViewProj(pg.clipmap_level, pg.virtual_page_x, pg.virtual_page_y);
                const uint32_t phys_slot = pg.physical_page_y * FVioVirtualShadowMap::kPhysicalPagesPerAxis + pg.physical_page_x;
                if (phys_slot < FVioVirtualShadowMap::kMaxPhysicalPages) vsm_phys_rendered_[phys_slot] = 1u;
            }
            vsm_has_unrendered_ = (total_unrendered > raster_cap);

            // Upload 128x512 R32_UINT page table via persistent vsm_pt_staging_ ONLY when changed
            if (clipmaps_changed || !dirty_pages.empty() || raster_cap > 0u || cur_frame == 0u || vsm_invalidated_this_frame) {
                vsm_upload_pt_.resize(65536u);
                for (uint32_t i = 0u; i < 65536u; ++i) {
                    uint32_t e = pt_ref[i];
                    if (FVioVirtualShadowMap::IsPageResident(e)) {
                        const uint32_t phys_slot = FVioVirtualShadowMap::UnpackPhysY(e) * FVioVirtualShadowMap::kPhysicalPagesPerAxis +
                                                   FVioVirtualShadowMap::UnpackPhysX(e);
                        if (FVioVirtualShadowMap::IsPageDirty(e) || phys_slot >= FVioVirtualShadowMap::kMaxPhysicalPages || vsm_phys_rendered_[phys_slot] == 0u) {
                            e &= ~0x00010000u;
                        }
                    }
                    vsm_upload_pt_[i] = e;
                }
                uint8_t* mp = nullptr;
                if (SUCCEEDED(vsm_pt_staging_s->Map(0, nullptr, reinterpret_cast<void**>(&mp))) && mp) {
                    for (uint32_t row = 0u; row < 512u; ++row) {
                        std::memcpy(mp + static_cast<size_t>(row) * vsm_pt_fp_.Footprint.RowPitch,
                                    vsm_upload_pt_.data() + static_cast<size_t>(row) * 128u, 128u * sizeof(uint32_t));
                    }
                    vsm_pt_staging_s->Unmap(0, nullptr);
                    auto ptCd = MakeTransition(vsm_page_table_tex_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
                    cmd_list_->ResourceBarrier(1, &ptCd);
                    D3D12_TEXTURE_COPY_LOCATION sl{vsm_pt_staging_s.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}; sl.PlacedFootprint = vsm_pt_fp_;
                    D3D12_TEXTURE_COPY_LOCATION dl{vsm_page_table_tex_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                    cmd_list_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
                    auto ptSr = MakeTransition(vsm_page_table_tex_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    cmd_list_->ResourceBarrier(1, &ptSr);
                }
            }

            if (raster_cap > 0u) {
                vsm_draws_.clear();
                vsm_draws_.reserve(draws.size());
                for (size_t i = 0; i < draws.size(); ++i) {
                    const auto& d = draws[i];
                    if (d.translucent || !d.cast_shadow || !d.in_shadow_range) continue;
                    auto it = mesh_cache_.find(d.mesh_id);
                    if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) continue;
                    const bool use_m = (d.masked || d.uniforms.extra_params[0] > 0.001f) && point_shadow_masked_pso_ != nullptr;
                    const uint32_t asrv = use_m ? scratch_draw_albedo_srv_[i] : white_srv_index_;
                    VsmShadowDrawDX12 sd{};
                    sd.vbv = {it->second.vb->GetGPUVirtualAddress(), static_cast<UINT>(sizeof(GpuVertex) * it->second.vertex_count), static_cast<UINT>(sizeof(GpuVertex))};
                    sd.ibv = {it->second.ib->GetGPUVirtualAddress(), static_cast<UINT>(it->second.index_stride * it->second.index_count), it->second.index_format};
                    sd.icount = (d.index_count > 0 && d.first_index + d.index_count <= it->second.index_count) ? d.index_count : it->second.index_count;
                    sd.fidx = (d.first_index + sd.icount <= it->second.index_count) ? d.first_index : 0u;
                    sd.asrv = asrv;
                    sd.draw_idx = i;
                    sd.bound_origin[0] = d.bound_origin[0]; sd.bound_origin[1] = d.bound_origin[1]; sd.bound_origin[2] = d.bound_origin[2];
                    sd.bound_radius = d.bound_radius;
                    sd.use_m = use_m;
                    vsm_draws_.push_back(sd);
                }

                uint8_t* pvp_m = nullptr;
                if (SUCCEEDED(vsm_page_vp_cb_s->Map(0, nullptr, reinterpret_cast<void**>(&pvp_m))) && pvp_m) {
                    for (uint32_t pi = 0u; pi < raster_cap; ++pi) {
                        std::memcpy(pvp_m + static_cast<size_t>(pi) * 256u, &batch_pages[pi].page_view_proj, sizeof(GpuMat4));
                    }
                    vsm_page_vp_cb_s->Unmap(0, nullptr);
                }
                auto atDw = MakeTransition(vsm_physical_atlas_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                cmd_list_->ResourceBarrier(1, &atDw);
                D3D12_CPU_DESCRIPTOR_HANDLE vdsv = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
                vdsv.ptr += static_cast<SIZE_T>(28u) * dsv_step_;
                cmd_list_->OMSetRenderTargets(0, nullptr, FALSE, &vdsv);
                ID3D12PipelineState* cur_vpso = nullptr;
                for (uint32_t pi = 0u; pi < raster_cap; ++pi) {
                    const auto& pg = batch_pages[pi];
                    const LONG px0 = static_cast<LONG>(pg.physical_page_x * 128u);
                    const LONG py0 = static_cast<LONG>(pg.physical_page_y * 128u);
                    D3D12_VIEWPORT vvp{static_cast<float>(px0), static_cast<float>(py0), 128.f, 128.f, 0.f, 1.f};
                    D3D12_RECT vsc{px0, py0, px0 + 128, py0 + 128};
                    cmd_list_->RSSetViewports(1, &vvp);
                    cmd_list_->RSSetScissorRects(1, &vsc);
                    cmd_list_->ClearDepthStencilView(vdsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 1, &vsc);
                    cmd_list_->SetGraphicsRootConstantBufferView(17, vsm_page_vp_cb_s->GetGPUVirtualAddress() + static_cast<UINT64>(pi) * 256u);
                    const float* pm = pg.page_view_proj.m;
                    const float page_half_w = std::max(vsm_.GetClipmap(pg.clipmap_level).page_world_size_cm * 0.5f, 1.0f);
                    const float min_r = (pg.clipmap_level == 3u) ? 150.f : ((pg.clipmap_level == 2u) ? 60.f : ((pg.clipmap_level == 1u) ? 15.f : 0.f));
                    for (const auto& sd : vsm_draws_) {
                        if (min_r > 0.f && sd.bound_radius > 0.f && sd.bound_radius < min_r) continue;
                        if (sd.bound_radius > 0.f) {
                            const float cx = pm[0]*sd.bound_origin[0] + pm[4]*sd.bound_origin[1] + pm[8]*sd.bound_origin[2] + pm[12];
                            const float cy = pm[1]*sd.bound_origin[0] + pm[5]*sd.bound_origin[1] + pm[9]*sd.bound_origin[2] + pm[13];
                            const float cw = pm[3]*sd.bound_origin[0] + pm[7]*sd.bound_origin[1] + pm[11]*sd.bound_origin[2] + pm[15];
                            const float inv_w = (std::fabs(cw) > 1e-4f) ? (1.0f / cw) : 1.0f;
                            const float sx = cx * inv_w, sy = cy * inv_w;
                            const float r_ndc = (sd.bound_radius / page_half_w) + 0.15f;
                            if (sx < -1.0f - r_ndc || sx > 1.0f + r_ndc || sy < -1.0f - r_ndc || sy > 1.0f + r_ndc) { ++vsm_cul_cnt; continue; }
                        }
                        ID3D12PipelineState* want = sd.use_m ? point_shadow_masked_pso_.Get() : point_shadow_pso_.Get();
                        if (want != cur_vpso) { cmd_list_->SetPipelineState(want); cur_vpso = want; }
                        if (sd.use_m) {
                            cmd_list_->SetGraphicsRootDescriptorTable(3, srvGpuHandle(sd.asrv));
                        }
                        cmd_list_->IASetVertexBuffers(0, 1, &sd.vbv);
                        cmd_list_->IASetIndexBuffer(&sd.ibv);
                        cmd_list_->SetGraphicsRootConstantBufferView(1, draw_cb_ring_s->GetGPUVirtualAddress() + sd.draw_idx * draw_stride);
                        cmd_list_->DrawIndexedInstanced(sd.icount, 1, sd.fidx, 0, 0);
                        ++vsm_sub_cnt;
                    }
                }
                auto atSr = MakeTransition(vsm_physical_atlas_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &atSr);
            }
            tsEnd(ts_vsm);
        } else if (run_vsm && vsm_cb_dirty_[slot] && vsm_cb_s && vsm_cb_cpu_valid_) {
            void* vp_ptr = nullptr;
            if (SUCCEEDED(vsm_cb_s->Map(0, nullptr, &vp_ptr)) && vp_ptr) {
                std::memcpy(vp_ptr, &vsm_cb_cpu_, sizeof(vsm_cb_cpu_));
                vsm_cb_s->Unmap(0, nullptr);
            }
            vsm_cb_dirty_[slot] = false;
        } else if (!run_vsm && vsm_cb_s) {
            VsmClipmapCBData vcb{};
            void* vp_ptr = nullptr;
            if (SUCCEEDED(vsm_cb_s->Map(0, nullptr, &vp_ptr)) && vp_ptr) { std::memcpy(vp_ptr, &vcb, sizeof(vcb)); vsm_cb_s->Unmap(0, nullptr); }
            vsm_cb_dirty_[slot] = true;
        }
        last_indirect_stats_.vsm_draws_submitted = vsm_sub_cnt;
        last_indirect_stats_.vsm_draws_culled = vsm_cul_cnt;

        // Pass 1d: GPU 3D Clustered Forward+ Light Culling
        const bool run_clustered = !clustered_lights_.empty() && clustered_cull_rs_ && clustered_cull_pso_ &&
                                   clustered_lights_buf_ && cluster_grid_buf_ && cluster_indices_buf_ && meshlet_cull_cb_s && cluster_info_cb_s;
        const bool run_rt_inline = ((aaa_flags & 64u) != 0u) && rt_tlas_ != nullptr && rt_inst_meta_buf_ != nullptr;
        // Fallback ReSTIR light packing for direct tests that did not call UploadRestirLights
        if (!restir_lights_explicit_ && ((aaa_flags & kRhiAaaFlagRtRestirDI) != 0u) && run_rt_inline) {
            std::vector<GpuClusteredLight> fallback_lights;
            const float sh_on = (frame.shadow_params[0] > 0.5f) ? 1.0f : 0.0f;
            if (!clustered_lights_.empty()) {
                fallback_lights = clustered_lights_;
                for (auto& l : fallback_lights) {
                    if (l.type_cos_inner[2] == 0.0f && sh_on > 0.5f) l.type_cos_inner[2] = 1.0f;
                    if (l.type_cos_inner[3] <= 0.0f) l.type_cos_inner[3] = 8.0f;
                }
            } else {
                const uint32_t pl_cnt = std::min(static_cast<uint32_t>(std::max(0.0f, frame.post_params[3])), 16u);
                for (uint32_t i = 0; i < pl_cnt; ++i) {
                    GpuClusteredLight gl{};
                    std::memcpy(gl.pos_radius, frame.point_lights[i].pos_radius, sizeof(gl.pos_radius));
                    std::memcpy(gl.color_inten, frame.point_lights[i].color_inten, sizeof(gl.color_inten));
                    gl.type_cos_inner[0] = 0.0f; gl.type_cos_inner[2] = sh_on; gl.type_cos_inner[3] = 8.0f;
                    fallback_lights.push_back(gl);
                }
                const uint32_t sl_cnt = std::min(static_cast<uint32_t>(std::max(0.0f, frame.cascade_splits[3])), 8u);
                for (uint32_t i = 0; i < sl_cnt; ++i) {
                    GpuClusteredLight gl{};
                    std::memcpy(gl.pos_radius, frame.spot_lights[i].pos_radius, sizeof(gl.pos_radius));
                    std::memcpy(gl.color_inten, frame.spot_lights[i].color_inten, sizeof(gl.color_inten));
                    std::memcpy(gl.dir_cos_outer, frame.spot_lights[i].dir_cos_outer, sizeof(gl.dir_cos_outer));
                    gl.type_cos_inner[0] = 1.0f;
                    gl.type_cos_inner[1] = frame.spot_lights[i].cos_inner_pad[0];
                    gl.type_cos_inner[2] = sh_on;
                    gl.type_cos_inner[3] = 8.0f;
                    fallback_lights.push_back(gl);
                }
                const uint32_t rl_cnt = std::min(static_cast<uint32_t>(std::max(0.0f, frame.fog_color[3])), 4u);
                for (uint32_t i = 0; i < rl_cnt; ++i) {
                    GpuClusteredLight gl{};
                    std::memcpy(gl.pos_radius, frame.rect_lights[i].pos_radius, sizeof(gl.pos_radius));
                    std::memcpy(gl.color_inten, frame.rect_lights[i].color_inten, sizeof(gl.color_inten));
                    const float* rw = frame.rect_lights[i].right_width;
                    const float* uh = frame.rect_lights[i].up_height;
                    float nx = rw[1] * uh[2] - rw[2] * uh[1];
                    float ny = rw[2] * uh[0] - rw[0] * uh[2];
                    float nz = rw[0] * uh[1] - rw[1] * uh[0];
                    const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (nl > 1e-5f) { nx /= nl; ny /= nl; nz /= nl; } else { nx = 0.0f; ny = 0.0f; nz = -1.0f; }
                    gl.dir_cos_outer[0] = nx; gl.dir_cos_outer[1] = ny; gl.dir_cos_outer[2] = nz; gl.dir_cos_outer[3] = rw[3];
                    gl.type_cos_inner[0] = 2.0f; gl.type_cos_inner[1] = uh[3];
                    gl.type_cos_inner[2] = sh_on; gl.type_cos_inner[3] = static_cast<float>(i);
                    fallback_lights.push_back(gl);
                }
            }
            if (!fallback_lights.empty()) {
                UploadRestirLightsInternal(fallback_lights);
                SyncRestirLightsToSlot(slot);
            } else {
                restir_light_count_ = 0u;
            }
        }
        // Determine HDR MRT mode before gating deferred RT direct passes (LDR fallback never runs Pass 2b-RT)
        bool has_ldr_only_custom_shader = false;
        for (const auto& d : draws) {
            if (!d.shadow_only && d.custom_shader_id.IsValid() &&
                custom_material_psos_.find(d.custom_shader_id) != custom_material_psos_.end() &&
                custom_material_mrt_psos_.find(d.custom_shader_id) == custom_material_mrt_psos_.end()) {
                has_ldr_only_custom_shader = true;
                break;
            }
        }
        const bool use_hdr_post = !has_ldr_only_custom_shader &&
                                  (((aaa_flags & 15u) != 0u) || ((aaa_flags & kRhiAaaFlagDebugMaterialDecode) != 0u)) &&
                                  hdr_color_ && hdr_post_ && albedo_metal_rt_ && gtao_raw_ && gtao_blur_ &&
                                  bloom_m0_ && bloom_m1_ && bloom_m2_ && taa_hist_[0] && taa_hist_[1] &&
                                  post_root_sig_ && sky_mrt_pso_ && pbr_mrt_opaque_pso_ &&
                                  pbr_mrt_instanced_pso_ && pbr_mrt_translucent_pso_ &&
                                  gtao_pso_ && gtao_blur_pso_ && viogi_pso_ &&
                                  bloom_thresh_pso_ && bloom_down_pso_ && bloom_up_pso_ && taa_tonemap_pso_;
        last_use_hdr_post_ = use_hdr_post;
        if (!use_hdr_post) {
            EnsureLdrFallbackPipelines();
        }

        const bool want_rt_soft_sun = use_hdr_post && ((aaa_flags & kRhiAaaFlagRtSoftShadows) != 0u) && run_rt_inline && (frame.shadow_params[0] > 0.5f);
        const bool want_restir_di = use_hdr_post && ((aaa_flags & kRhiAaaFlagRtRestirDI) != 0u) && run_rt_inline && restir_light_count_ > 0u && restir_lights_s != nullptr;
        const bool can_inplace_resolve = typed_uav_load_rgba16f_ && (hdr_uav_index_ != 0u);
        const bool need_resolve_tmp = !can_inplace_resolve;
        if (want_rt_soft_sun) EnsureSunDirectTarget();
        const bool rt_direct_ready = (want_rt_soft_sun || want_restir_di)
            ? (EnsureRtDirectPipelines() && EnsureRtDirectTargets(want_rt_soft_sun, want_restir_di, need_resolve_tmp))
            : false;
        const bool run_rt_soft_sun = want_rt_soft_sun && rt_direct_ready && sun_direct_rt_ && rt_sun_raw_ &&
                                     rt_soft_sun_pso_ && rt_soft_sun_denoise_pso_ && rt_direct_resolve_pso_;
        const bool run_restir_di = want_restir_di && rt_direct_ready && rt_restir_di_raw_ &&
                                   rt_restir_di_temp_pso_ && rt_restir_di_spatial_pso_ && rt_restir_di_denoise_pso_ && rt_direct_resolve_pso_;
        const bool rt_refl_on = run_rt_inline && (rt_refl_ao_pso_ != nullptr) && (rt_dispatch_limits_.max_reflection_bounces > 0u);
        if (cluster_info_cb_s) {
            ClusterInfoCBData ci{};
            ci.info[0] = run_clustered ? static_cast<uint32_t>(clustered_lights_.size()) : 0u;
            ci.info[1] = (run_clustered ? 1u : 0u) | (run_rt_inline ? 2u : 0u) |
                         (run_rt_soft_sun ? 4u : 0u) | (run_restir_di ? 8u : 0u) |
                         (rt_refl_on ? 16u : 0u) | 32u;
            ci.info[2] = static_cast<uint32_t>(width_);
            ci.info[3] = static_cast<uint32_t>(height_);
            void* p = nullptr;
            if (SUCCEEDED(cluster_info_cb_s->Map(0, nullptr, &p)) && p) { std::memcpy(p, &ci, sizeof(ci)); cluster_info_cb_s->Unmap(0, nullptr); }
        }
        bool enable_dx12_async = true;
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.AsyncCompute"))) {
            enable_dx12_async = (cv->GetInt() != 0);
        }
        bool dx12_async_submitted = false;
        bool dx12_direct_clustered_ran = false;
        uint32_t dx12_async_dispatches = 0u;
        if (run_clustered) {
            const bool use_async_cluster = enable_dx12_async && async_compute_queue_ && async_compute_alloc_[slot] &&
                                           async_compute_cmd_list_ && async_compute_fence_ && async_cluster_cb_[slot];
            if (use_async_cluster) {
                if (async_compute_slot_fence_[slot] > 0u &&
                    async_compute_fence_->GetCompletedValue() < async_compute_slot_fence_[slot] && fence_event_) {
                    async_compute_fence_->SetEventOnCompletion(async_compute_slot_fence_[slot], fence_event_);
                    WaitForSingleObject(fence_event_, INFINITE);
                }
                MeshletCullCBData mcb{};
                mcb.counts[1] = static_cast<uint32_t>(clustered_lights_.size());
                void* p = nullptr;
                if (SUCCEEDED(async_cluster_cb_[slot]->Map(0, nullptr, &p)) && p) {
                    std::memcpy(p, &mcb, sizeof(mcb));
                    async_cluster_cb_[slot]->Unmap(0, nullptr);
                }
                if (SUCCEEDED(async_compute_alloc_[slot]->Reset()) &&
                    SUCCEEDED(async_compute_cmd_list_->Reset(async_compute_alloc_[slot].Get(), nullptr))) {
                    // Buffers start in COMMON, implicitly promote on COMPUTE queue, and decay back to COMMON at ExecuteCommandLists end.
                    async_compute_cmd_list_->SetComputeRootSignature(clustered_cull_rs_.Get());
                    async_compute_cmd_list_->SetPipelineState(clustered_cull_pso_.Get());
                    async_compute_cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                    async_compute_cmd_list_->SetComputeRootConstantBufferView(1, async_cluster_cb_[slot]->GetGPUVirtualAddress());
                    async_compute_cmd_list_->SetComputeRootShaderResourceView(2, clustered_lights_buf_->GetGPUVirtualAddress());
                    async_compute_cmd_list_->SetComputeRootUnorderedAccessView(3, cluster_grid_buf_->GetGPUVirtualAddress());
                    async_compute_cmd_list_->SetComputeRootUnorderedAccessView(4, cluster_indices_buf_->GetGPUVirtualAddress());
                    async_compute_cmd_list_->Dispatch(4u, 3u, 6u);
                    if (SUCCEEDED(async_compute_cmd_list_->Close())) {
                        ID3D12CommandList* ac_lists[] = {async_compute_cmd_list_.Get()};
                        async_compute_queue_->ExecuteCommandLists(1, ac_lists);
                        const uint64_t ac_fv = ++async_compute_fence_val_;
                        async_compute_queue_->Signal(async_compute_fence_.Get(), ac_fv);
                        async_compute_slot_fence_[slot] = ac_fv;
                        dx12_async_submitted = true;
                        dx12_async_dispatches++;
                    }
                }
            }
            if (!dx12_async_submitted) {
                const int ts_cl = tsBegin("ClusteredLightCull");
                MeshletCullCBData mcb{};
                mcb.counts[1] = static_cast<uint32_t>(clustered_lights_.size());
                void* p = nullptr;
                if (SUCCEEDED(meshlet_cull_cb_s->Map(0, nullptr, &p)) && p) { std::memcpy(p, &mcb, sizeof(mcb)); meshlet_cull_cb_s->Unmap(0, nullptr); }
                // Buffers start in COMMON; implicitly promote COMMON -> UNORDERED_ACCESS on first UAV dispatch
                cmd_list_->SetComputeRootSignature(clustered_cull_rs_.Get());
                cmd_list_->SetPipelineState(clustered_cull_pso_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootConstantBufferView(1, meshlet_cull_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(2, clustered_lights_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(3, cluster_grid_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(4, cluster_indices_buf_->GetGPUVirtualAddress());
                cmd_list_->Dispatch(4u, 3u, 6u);
                D3D12_RESOURCE_BARRIER cToS[2] = {
                    MakeTransition(cluster_grid_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    MakeTransition(cluster_indices_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                };
                cmd_list_->ResourceBarrier(2, cToS);
                dx12_direct_clustered_ran = true;
                tsEnd(ts_cl);
                cmd_list_->SetGraphicsRootSignature(gfx_root_sig_.Get());
                cmd_list_->SetGraphicsRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
            }
        }
        last_indirect_stats_.async_compute_active = dx12_async_submitted;
        last_indirect_stats_.async_compute_dispatches = dx12_async_dispatches;

        // Update SubstrateWpoCB wind amplitude from CPU shadow (never read back from write-combined UPLOAD heap!)
        if (substrate_wpo_cb_s) {
            float wind_amp = 0.0f;
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Foliage.Wind"))) {
                if (cv->GetInt() != 0) wind_amp = 4.5f;
            }
            substrate_wpo_data_.wpo_params[0] = wind_amp;
            substrate_wpo_data_.wpo_params[1] = 0.025f;
            substrate_wpo_data_.wpo_params[2] = 2.1f;
            substrate_wpo_data_.wpo_params[3] = 1.0f / 60.0f;
            substrate_wpo_data_.absorb[3] = 1.0f;
            void* p = nullptr;
            if (SUCCEEDED(substrate_wpo_cb_s->Map(0, nullptr, &p)) && p) {
                std::memcpy(p, &substrate_wpo_data_, sizeof(substrate_wpo_data_));
                substrate_wpo_cb_s->Unmap(0, nullptr);
            }
        }

        // Pass 2: Main Color (HDR MRT -> Post -> Tonemap, or fallback LDR for LDR-only custom shaders) + Aux MRT
        D3D12_VIEWPORT vp{0.f, 0.f, static_cast<float>(width_), static_cast<float>(height_), 0.f, 1.f};
        D3D12_RECT scissor{0, 0, width_, height_};
        cmd_list_->RSSetViewports(1, &vp);
        cmd_list_->RSSetScissorRects(1, &scissor);

        auto rtv_handle = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
        auto nr_rtv = rtv_handle; nr_rtv.ptr += static_cast<SIZE_T>(1u) * rtv_step_;
        auto vel_rtv = rtv_handle; vel_rtv.ptr += static_cast<SIZE_T>(2u) * rtv_step_;
        auto pick_rtv = rtv_handle; pick_rtv.ptr += static_cast<SIZE_T>(3u) * rtv_step_;
        auto hdr_rtv = rtv_handle; hdr_rtv.ptr += static_cast<SIZE_T>(4u) * rtv_step_;
        auto hdr_post_rtv = rtv_handle; hdr_post_rtv.ptr += static_cast<SIZE_T>(5u) * rtv_step_;
        auto gtao_raw_rtv = rtv_handle; gtao_raw_rtv.ptr += static_cast<SIZE_T>(6u) * rtv_step_;
        auto gtao_blur_rtv = rtv_handle; gtao_blur_rtv.ptr += static_cast<SIZE_T>(7u) * rtv_step_;
        auto taa0_rtv = rtv_handle; taa0_rtv.ptr += static_cast<SIZE_T>(10u) * rtv_step_;
        auto taa1_rtv = rtv_handle; taa1_rtv.ptr += static_cast<SIZE_T>(11u) * rtv_step_;
        auto am_rtv = rtv_handle; am_rtv.ptr += static_cast<SIZE_T>(13u) * rtv_step_;
        auto sun_dir_rtv = rtv_handle; sun_dir_rtv.ptr += static_cast<SIZE_T>(14u) * rtv_step_;
        auto dsv_handle = dsv_heap_->GetCPUDescriptorHandleForHeapStart();

        const bool has_aux_targets = (velocity_rt_ != nullptr && actor_pick_rt_ != nullptr);
        const bool has_sun_direct = (sun_direct_rt_ != nullptr);
        D3D12_RESOURCE_BARRIER pre_barriers[7]{};
        UINT pre_b_cnt = 0u;
        pre_barriers[pre_b_cnt++] = MakeTransition(offscreen_color_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        pre_barriers[pre_b_cnt++] = MakeTransition(normal_rough_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        if (has_aux_targets) {
            pre_barriers[pre_b_cnt++] = MakeTransition(velocity_rt_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            pre_barriers[pre_b_cnt++] = MakeTransition(actor_pick_rt_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        }
        if (use_hdr_post) {
            pre_barriers[pre_b_cnt++] = MakeTransition(hdr_color_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            pre_barriers[pre_b_cnt++] = MakeTransition(albedo_metal_rt_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            if (has_sun_direct) {
                pre_barriers[pre_b_cnt++] = MakeTransition(sun_direct_rt_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            }
        }
        cmd_list_->ResourceBarrier(pre_b_cnt, pre_barriers);

        const float clear_col[4] = {0.35f, 0.55f, 0.80f, 1.0f};
        const float clear_zero[4] = {0.f, 0.f, 0.f, 0.f};
        cmd_list_->ClearRenderTargetView(rtv_handle, clear_col, 0, nullptr);
        cmd_list_->ClearRenderTargetView(nr_rtv, clear_zero, 0, nullptr);
        if (has_aux_targets) {
            cmd_list_->ClearRenderTargetView(vel_rtv, clear_zero, 0, nullptr);
            cmd_list_->ClearRenderTargetView(pick_rtv, clear_zero, 0, nullptr);
        }
        if (use_hdr_post) {
            cmd_list_->ClearRenderTargetView(hdr_rtv, clear_zero, 0, nullptr);
            cmd_list_->ClearRenderTargetView(am_rtv, clear_zero, 0, nullptr);
            if (has_sun_direct) {
                cmd_list_->ClearRenderTargetView(sun_dir_rtv, clear_zero, 0, nullptr);
            }
        }
        cmd_list_->ClearDepthStencilView(dsv_handle, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);

        const int ts_geom = tsBegin("HdrGeometryMRT");
        cmd_list_->SetGraphicsRootDescriptorTable(34, srvGpuHandle(sky_atmo_srv_base_));
        // Sky pass (RTV[3] uses null RTV descriptor when sun_direct_rt_ is not allocated, #156)
        if (use_hdr_post) {
            D3D12_CPU_DESCRIPTOR_HANDLE hdr_mrts[4] = {hdr_rtv, nr_rtv, am_rtv, sun_dir_rtv};
            cmd_list_->OMSetRenderTargets(4, hdr_mrts, FALSE, &dsv_handle);
            cmd_list_->SetPipelineState(sky_mrt_pso_.Get());
        } else {
            cmd_list_->OMSetRenderTargets(1, &rtv_handle, FALSE, &dsv_handle);
            cmd_list_->SetPipelineState(sky_pso_.Get());
        }
        cmd_list_->DrawInstanced(3, 1, 0, 0);

        // Bind shared shadow/IBL/BRDF/point-shadow/probe/depth/HUD-img descriptors for PBR
        auto bindGfxRootStatic = [&]() {
            cmd_list_->SetGraphicsRootSignature(gfx_root_sig_.Get());
            cmd_list_->SetGraphicsRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootDescriptorTable(4, srvGpuHandle(shadow_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(8, srvGpuHandle(ibl_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(9, srvGpuHandle(brdf_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(11, srvGpuHandle(white_srv_index_));
            if (point_shadow_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(12, point_shadow_cb_s->GetGPUVirtualAddress());
            if (surface_cache_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(13, surface_cache_cb_s->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootDescriptorTable(14, srvGpuHandle(default_depth_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(15, srvGpuHandle(point_shadow_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(16, srvGpuHandle(probe_sh_srv_base_));
            if (mpc_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(18, mpc_cb_s->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootDescriptorTable(19, srvGpuHandle(has_rvt_ && vt_page_srv_index_ ? vt_page_srv_index_ : zero_rgba8_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(20, srvGpuHandle(has_rvt_ && vt_atlas_srv_index_ ? vt_atlas_srv_index_ : white_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(21, srvGpuHandle(vsm_page_table_srv_index_ ? vsm_page_table_srv_index_ : default_r32u_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(22, srvGpuHandle(vsm_atlas_srv_index_ ? vsm_atlas_srv_index_ : default_depth_srv_index_));
            if (substrate_wpo_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(24, substrate_wpo_cb_s->GetGPUVirtualAddress());
            if (vsm_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(25, vsm_cb_s->GetGPUVirtualAddress());
            if (cluster_info_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(26, cluster_info_cb_s->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootDescriptorTable(27, srvGpuHandle(zero_hdr_srv_index_));
            if (clustered_lights_buf_) cmd_list_->SetGraphicsRootShaderResourceView(28, clustered_lights_buf_->GetGPUVirtualAddress());
            if (cluster_grid_buf_) cmd_list_->SetGraphicsRootShaderResourceView(29, cluster_grid_buf_->GetGPUVirtualAddress());
            if (cluster_indices_buf_) cmd_list_->SetGraphicsRootShaderResourceView(30, cluster_indices_buf_->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootShaderResourceView(31, rt_tlas_ ? rt_tlas_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootShaderResourceView(32, rt_inst_meta_buf_ ? rt_inst_meta_buf_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootShaderResourceView(33, rt_inst_geom_buf_ ? rt_inst_geom_buf_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootDescriptorTable(34, srvGpuHandle(sky_atmo_srv_base_));
        };
        bindGfxRootStatic();

        // Extract 6 clip frustum planes for GPU-driven culling + two-phase Hi-Z stats
        float fplanes[6][4]{};
        {
            const float* m = frame.view_proj.m; // column-major
            auto setPlane = [&](int idx, float a, float b, float c, float d) {
                float inv = 1.0f / std::max(std::sqrt(a * a + b * b + c * c), 1e-6f);
                fplanes[idx][0] = a * inv; fplanes[idx][1] = b * inv; fplanes[idx][2] = c * inv; fplanes[idx][3] = d * inv;
            };
            setPlane(0, m[3] + m[0], m[7] + m[4], m[11] + m[8],  m[15] + m[12]);
            setPlane(1, m[3] - m[0], m[7] - m[4], m[11] - m[8],  m[15] - m[12]);
            setPlane(2, m[3] + m[1], m[7] + m[5], m[11] + m[9],  m[15] + m[13]);
            setPlane(3, m[3] - m[1], m[7] - m[5], m[11] - m[9],  m[15] - m[13]);
            setPlane(4, m[2],        m[6],        m[10],         m[14]);
            setPlane(5, m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);
        }
        auto projectCenter = [&](const float p[3], float& nx, float& ny, float& nz) -> bool {
            const float* m = frame.view_proj.m;
            float cx = m[0]*p[0] + m[4]*p[1] + m[8]*p[2]  + m[12];
            float cy = m[1]*p[0] + m[5]*p[1] + m[9]*p[2]  + m[13];
            float cz = m[2]*p[0] + m[6]*p[1] + m[10]*p[2] + m[14];
            float cw = m[3]*p[0] + m[7]*p[1] + m[11]*p[2] + m[15];
            if (cw <= 1e-4f) return false;
            nx = cx / cw; ny = cy / cw; nz = cz / cw;
            return true;
        };
        auto isOccludedBy = [&](const RenderDrawItem& d, const std::vector<PrevOccluderBounds>& occs) -> bool {
            if (d.bound_radius <= 0.0f || occs.empty()) return false;
            float nx = 0, ny = 0, nz = 0;
            if (!projectCenter(d.bound_origin, nx, ny, nz)) return false;
            for (const auto& o : occs) {
                if (nx >= o.min_x && nx <= o.max_x && ny >= o.min_y && ny <= o.max_y && nz > o.max_z + 0.0005f) {
                    return true;
                }
            }
            return false;
        };
        const bool do_occ_stats = (draws.size() <= 128u);
        std::vector<PrevOccluderBounds> curr_occluders;
        if (do_occ_stats) {
            for (const auto& d : draws) {
                if (!d.translucent && !d.shadow_only && d.bound_radius >= 150.0f) {
                    float nx = 0, ny = 0, nz = 0;
                    if (projectCenter(d.bound_origin, nx, ny, nz) && nz > 0.0f && nz < 0.999f) {
                        float dcam = std::sqrt(std::max(1.0f,
                            (d.bound_origin[0] - frame.camera_pos[0]) * (d.bound_origin[0] - frame.camera_pos[0]) +
                            (d.bound_origin[1] - frame.camera_pos[1]) * (d.bound_origin[1] - frame.camera_pos[1]) +
                            (d.bound_origin[2] - frame.camera_pos[2]) * (d.bound_origin[2] - frame.camera_pos[2])));
                        float span = std::clamp((d.bound_radius / dcam) * 0.6f, 0.02f, 1.5f);
                        curr_occluders.push_back({nx - span, nx + span, ny - span, ny + span, nz});
                    }
                }
            }
        }
        bool indirect_cull_on = false;
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) {
            indirect_cull_on = (cv->GetInt() != 0);
        }
        uintptr_t used_psos_arr[32]{};
        uint32_t used_psos_cnt = 0u;
        auto recordPso = [&](uintptr_t p) {
            for (uint32_t pi = 0u; pi < used_psos_cnt; ++pi) {
                if (used_psos_arr[pi] == p) return;
            }
            if (used_psos_cnt < 32u) used_psos_arr[used_psos_cnt++] = p;
        };
        uint32_t submitted_draws = 0u;
        uint32_t culled_draws = 0u;
        uint32_t retested_draws = 0u;
        uint32_t rescued_draws = 0u;
        uint32_t meshlet_draws = 0u;
        uint32_t meshlet_custom = 0u;
        uint32_t meshlet_groups = 0u;
        auto& draw_visible = scratch_draw_visible_;
        draw_visible.assign(draws.size(), 1u);
        for (size_t i = 0; i < draws.size(); ++i) {
            const auto& d = draws[i];
            if (d.shadow_only) {
                draw_visible[i] = 0u;
                continue;
            }
            bool in_frustum = true;
            if (indirect_cull_on && d.bound_radius > 0.0f) {
                for (int pi = 0; pi < 6; ++pi) {
                    float dist = fplanes[pi][0] * d.bound_origin[0] +
                                 fplanes[pi][1] * d.bound_origin[1] +
                                 fplanes[pi][2] * d.bound_origin[2] + fplanes[pi][3];
                    if (dist < -d.bound_radius) { in_frustum = false; break; }
                }
            }
            if (!in_frustum) {
                draw_visible[i] = 0u;
                ++culled_draws;
                continue;
            }
            if (do_occ_stats && !d.translucent && d.bound_radius > 0.0f && d.bound_radius < 150.0f && isOccludedBy(d, prev_occluders_)) {
                ++retested_draws;
                if (!isOccludedBy(d, curr_occluders)) {
                    ++rescued_draws;
                }
            }
        }
        prev_occluders_ = std::move(curr_occluders);

        if (has_rvt_ && rvt_uniforms_.dims_enabled[3] != 0u) {
            const uint32_t ptw = std::max(1u, rvt_uniforms_.dims_enabled[0]);
            const uint32_t pth = std::max(1u, rvt_uniforms_.dims_enabled[1]);
            for (const auto& d : draws) {
                if (d.shadow_only) continue;
                float wx = d.uniforms.model.m[12];
                float wy = d.uniforms.model.m[13];
                float u = (wx - rvt_uniforms_.world_min_inv_size[0]) * rvt_uniforms_.world_min_inv_size[2];
                float v = (wy - rvt_uniforms_.world_min_inv_size[1]) * rvt_uniforms_.world_min_inv_size[3];
                if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f) {
                    uint32_t tx = std::min(ptw - 1u, static_cast<uint32_t>(u * static_cast<float>(ptw)));
                    uint32_t ty = std::min(pth - 1u, static_cast<uint32_t>(v * static_cast<float>(pth)));
                    pending_rvt_feedback_.push_back({0u, tx, ty, 1u});
                }
            }
            if (pending_rvt_feedback_.empty()) {
                pending_rvt_feedback_.push_back({0u, ptw / 2u, pth / 2u, 1u});
            }
        }

        // Pass 1e: Per-Draw MeshletCullCB Ring (slot 0 reserved for clustered_light_cull_cs)
        // Issue #157: Skip dead meshlet_cull_cs compute dispatches when HW mesh shaders (meshlet_as) perform culling directly!
        auto& draw_ml_cb_slot = scratch_draw_ml_cb_slot_;
        draw_ml_cb_slot.assign(draws.size(), 0u);
        {
            uint32_t ml_draw_count = 0u;
            for (size_t i = 0; i < draws.size(); ++i) {
                if (!draw_visible[i] || !draws[i].use_meshlet_shader) continue;
                const Uuid7 ml_key = draws[i].meshlet_id.IsValid() ? draws[i].meshlet_id : draws[i].mesh_id;
                auto mit = meshlet_cache_.find(ml_key);
                if (mit != meshlet_cache_.end() && mit->second.meshlets_buf && !mit->second.cpu.meshlets.empty()) {
                    ++ml_draw_count;
                }
            }
            if (ml_draw_count > 0u) {
                EnsureMeshletPipelines();
                const uint32_t needed_slots = 1u + ml_draw_count;
                if (!meshlet_cull_cb_s || needed_slots > meshlet_cull_cap_s) {
                    const uint32_t new_cap = std::max<uint32_t>(needed_slots, std::max<uint32_t>(256u, meshlet_cull_cap_s * 2u));
                    auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
                    auto rrd = MakeBufferDesc(static_cast<UINT64>(new_cap) * 256u);
                    ComPtr<ID3D12Resource> new_cb;
                    if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rrd,
                                                                   D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&new_cb)))) {
                        if (meshlet_cull_cb_s) transient_bufs.push_back(std::move(meshlet_cull_cb_s));
                        meshlet_cull_cb_s = std::move(new_cb);
                        meshlet_cull_cap_s = new_cap;
                    }
                }
                const float proj_scale = std::max(0.5f, std::sqrt(
                    frame.view_proj.m[1] * frame.view_proj.m[1] +
                    frame.view_proj.m[5] * frame.view_proj.m[5] +
                    frame.view_proj.m[9] * frame.view_proj.m[9]));
                uint8_t* cb_base = nullptr;
                uint32_t next_slot = 1u;
                if (meshlet_cull_cb_s && SUCCEEDED(meshlet_cull_cb_s->Map(0, nullptr, reinterpret_cast<void**>(&cb_base))) && cb_base) {
                    for (size_t i = 0; i < draws.size(); ++i) {
                        if (!draw_visible[i] || !draws[i].use_meshlet_shader) continue;
                        const Uuid7 ml_key = draws[i].meshlet_id.IsValid() ? draws[i].meshlet_id : draws[i].mesh_id;
                        auto mit = meshlet_cache_.find(ml_key);
                        if (mit == meshlet_cache_.end() || !mit->second.meshlets_buf) continue;
                        const uint32_t mcnt = static_cast<uint32_t>(mit->second.cpu.meshlets.size());
                        if (mcnt == 0u || next_slot >= meshlet_cull_cap_s) continue;
                        const float* mm = draws[i].uniforms.model.m;
                        const float sx = std::sqrt(mm[0] * mm[0] + mm[1] * mm[1] + mm[2] * mm[2]);
                        const float sy = std::sqrt(mm[4] * mm[4] + mm[5] * mm[5] + mm[6] * mm[6]);
                        const float sz = std::sqrt(mm[8] * mm[8] + mm[9] * mm[9] + mm[10] * mm[10]);
                        MeshletCullCBData mcb{};
                        std::memcpy(mcb.frustum, fplanes, sizeof(fplanes));
                        mcb.lod[0] = 2.0f;
                        mcb.lod[1] = static_cast<float>(height_) * 0.5f * proj_scale;
                        mcb.lod[2] = static_cast<float>(height_);
                        mcb.lod[3] = std::max(1e-3f, std::max(sx, std::max(sy, sz)));
                        mcb.counts[0] = mcnt;
                        mcb.counts[1] = static_cast<uint32_t>(clustered_lights_.size());
                        std::memcpy(cb_base + static_cast<size_t>(next_slot) * 256u, &mcb, sizeof(mcb));
                        draw_ml_cb_slot[i] = next_slot++;
                    }
                    meshlet_cull_cb_s->Unmap(0, nullptr);
                }
                const bool hw_meshlet_active = use_hdr_post && meshlet_hw_rs_ && meshlet_hw_pso_;
                if (!hw_meshlet_active && meshlet_cull_rs_ && meshlet_cull_pso_ && meshlet_cull_cb_s && next_slot > 1u) {
                    const int ts_ml = tsBegin("MeshletCull");
                    cmd_list_->SetComputeRootSignature(meshlet_cull_rs_.Get());
                    cmd_list_->SetPipelineState(meshlet_cull_pso_.Get());
                    cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                    for (size_t i = 0; i < draws.size(); ++i) {
                        if (draw_ml_cb_slot[i] == 0u) continue;
                        const Uuid7 ml_key = draws[i].meshlet_id.IsValid() ? draws[i].meshlet_id : draws[i].mesh_id;
                        auto mit = meshlet_cache_.find(ml_key);
                        if (mit == meshlet_cache_.end() || !mit->second.meshlets_buf || !mit->second.vis_buf) continue;
                        const uint32_t mcnt = static_cast<uint32_t>(mit->second.cpu.meshlets.size());
                        cmd_list_->SetComputeRootConstantBufferView(1, draw_cb_ring_s->GetGPUVirtualAddress() + i * draw_stride);
                        cmd_list_->SetComputeRootConstantBufferView(2, meshlet_cull_cb_s->GetGPUVirtualAddress() + static_cast<UINT64>(draw_ml_cb_slot[i]) * 256u);
                        cmd_list_->SetComputeRootShaderResourceView(3, mit->second.meshlets_buf->GetGPUVirtualAddress());
                        cmd_list_->SetComputeRootUnorderedAccessView(4, mit->second.vis_buf->GetGPUVirtualAddress());
                        cmd_list_->Dispatch((mcnt + 63u) / 64u, 1u, 1u);
                    }
                    tsEnd(ts_ml);
                    bindGfxRootStatic();
                }
            }
        }

        // Opaque & Translucent PBR passes (Issue #157: hoisted cl6, sticky meshlet RS, dedup PSO/SRV/VB/IB!)
        ComPtr<ID3D12GraphicsCommandList6> cl6;
        if (meshlet_hw_pso_) {
            (void)cmd_list_.As(&cl6);
        }
        auto bindMeshletRootStatic = [&]() {
            cmd_list_->SetGraphicsRootSignature(meshlet_hw_rs_.Get());
            cmd_list_->SetPipelineState(meshlet_hw_pso_.Get());
            cmd_list_->SetGraphicsRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
            if (vsm_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(3, vsm_cb_s->GetGPUVirtualAddress());
            if (point_shadow_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(4, point_shadow_cb_s->GetGPUVirtualAddress());
            if (surface_cache_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(5, surface_cache_cb_s->GetGPUVirtualAddress());
            if (mpc_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(6, mpc_cb_s->GetGPUVirtualAddress());
            if (cluster_info_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(7, cluster_info_cb_s->GetGPUVirtualAddress());
            if (clustered_lights_buf_) cmd_list_->SetGraphicsRootShaderResourceView(12, clustered_lights_buf_->GetGPUVirtualAddress());
            if (cluster_grid_buf_) cmd_list_->SetGraphicsRootShaderResourceView(13, cluster_grid_buf_->GetGPUVirtualAddress());
            if (cluster_indices_buf_) cmd_list_->SetGraphicsRootShaderResourceView(14, cluster_indices_buf_->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootDescriptorTable(16, srvGpuHandle(shadow_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(19, srvGpuHandle(vsm_page_table_srv_index_ ? vsm_page_table_srv_index_ : default_r32u_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(20, srvGpuHandle(vsm_atlas_srv_index_ ? vsm_atlas_srv_index_ : default_depth_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(21, srvGpuHandle(ibl_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(22, srvGpuHandle(brdf_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(23, srvGpuHandle(point_shadow_srv_index_));
            cmd_list_->SetGraphicsRootDescriptorTable(24, srvGpuHandle(probe_sh_srv_base_));
            cmd_list_->SetGraphicsRootShaderResourceView(25, rt_tlas_ ? rt_tlas_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootShaderResourceView(26, rt_inst_meta_buf_ ? rt_inst_meta_buf_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootDescriptorTable(27, srvGpuHandle(default_depth_srv_index_));
            cmd_list_->SetGraphicsRootShaderResourceView(28, rt_inst_geom_buf_ ? rt_inst_geom_buf_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
            cmd_list_->SetGraphicsRootDescriptorTable(29, srvGpuHandle(sky_atmo_srv_base_));
            cmd_list_->SetGraphicsRootDescriptorTable(30, srvGpuHandle(zero_hdr_srv_index_));
        };

        auto drawSubset = [&](bool translucent_pass) {
            bool bound_meshlet_rs = false;
            ID3D12PipelineState* cur_draw_pso = nullptr;
            uint32_t cur_albedo_srv = UINT_MAX, cur_norm_srv = UINT_MAX, cur_rough_srv = UINT_MAX;
            ID3D12Resource* cur_vb = nullptr;
            ID3D12Resource* cur_ib = nullptr;
            for (size_t i = 0; i < draws.size(); ++i) {
                const auto& d = draws[i];
                if (d.translucent != translucent_pass || !draw_visible[i]) continue;
                auto it = mesh_cache_.find(d.mesh_id);
                if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) continue;

                bool use_inst = (!translucent_pass && d.instance_models && d.instance_count > 1 && inst_buf && (use_hdr_post ? pbr_mrt_instanced_pso_ != nullptr : pbr_instanced_pso_ != nullptr));
                bool need_discard_ps = d.masked || (d.uniforms.extra_params[0] > 0.001f) || (d.uniforms.material_flags[2] > 3.5f) || (d.uniforms.base_color[3] < 0.30f);
                ID3D12PipelineState* draw_pso = use_hdr_post
                    ? (use_inst ? ((need_discard_ps && pbr_mrt_instanced_masked_pso_) ? pbr_mrt_instanced_masked_pso_.Get() : pbr_mrt_instanced_pso_.Get())
                                : (translucent_pass ? pbr_mrt_translucent_pso_.Get()
                                                    : ((need_discard_ps && pbr_mrt_masked_pso_) ? pbr_mrt_masked_pso_.Get() : pbr_mrt_opaque_pso_.Get())))
                    : (use_inst ? pbr_instanced_pso_.Get()
                                : (translucent_pass ? pbr_translucent_pso_.Get() : pbr_opaque_pso_.Get()));
                if (!use_hdr_post && !use_inst && d.custom_shader_id.IsValid()) {
                    auto cit = custom_material_psos_.find(d.custom_shader_id);
                    if (cit != custom_material_psos_.end() && cit->second) draw_pso = cit->second.Get();
                } else if (use_hdr_post && !use_inst && d.custom_shader_id.IsValid()) {
                    auto cit = custom_material_mrt_psos_.find(d.custom_shader_id);
                    if (cit != custom_material_mrt_psos_.end() && cit->second) draw_pso = cit->second.Get();
                } else if (use_hdr_post && !translucent_pass && !use_inst && !d.custom_shader_id.IsValid()) {
                    if (std::fabs(d.uniforms.material_flags[2] - 3.0f) < 0.25f) {
                        EnsureSubstrateWpoPipelines();
                        if (pbr_wpo_mrt_pso_) draw_pso = pbr_wpo_mrt_pso_.Get();
                    } else if (std::fabs(d.uniforms.material_flags[2] - 2.0f) < 0.25f) {
                        EnsureSubstrateWpoPipelines();
                        if (pbr_substrate_mrt_pso_) draw_pso = pbr_substrate_mrt_pso_.Get();
                    }
                }
                const Uuid7 ml_key = d.meshlet_id.IsValid() ? d.meshlet_id : d.mesh_id;
                const uint32_t albedo_srv = scratch_draw_albedo_srv_[i];
                const uint32_t norm_srv = scratch_draw_norm_srv_[i];
                const uint32_t rough_srv = scratch_draw_rough_srv_[i];

                // Hardware SM 6.5 Mesh Shader path (sticky meshlet_hw_rs_ eliminates ~18K redundant root bindings/frame, #157)
                if (use_hdr_post && !translucent_pass && !use_inst && !d.custom_shader_id.IsValid() &&
                    d.use_meshlet_shader && draw_ml_cb_slot[i] > 0u && meshlet_hw_rs_ && meshlet_hw_pso_ && meshlet_cull_cb_s && cl6) {
                    auto mit = meshlet_cache_.find(ml_key);
                    if (mit != meshlet_cache_.end() && mit->second.meshlets_buf && mit->second.vbuf &&
                        mit->second.vidx_buf && mit->second.tidx_buf) {
                        const uint32_t mcnt = static_cast<uint32_t>(mit->second.cpu.meshlets.size());
                        if (mcnt > 0u) {
                            ++meshlet_draws;
                            meshlet_groups += mcnt;
                            recordPso(reinterpret_cast<uintptr_t>(meshlet_hw_pso_.Get()));
                            ++submitted_draws;
                            if (!bound_meshlet_rs) {
                                bindMeshletRootStatic();
                                bound_meshlet_rs = true;
                                cur_draw_pso = meshlet_hw_pso_.Get();
                                cur_albedo_srv = cur_norm_srv = cur_rough_srv = UINT_MAX;
                            }
                            cmd_list_->SetGraphicsRootConstantBufferView(1, draw_cb_ring_s->GetGPUVirtualAddress() + i * draw_stride);
                            cmd_list_->SetGraphicsRootConstantBufferView(2, meshlet_cull_cb_s->GetGPUVirtualAddress() + static_cast<UINT64>(draw_ml_cb_slot[i]) * 256u);
                            cmd_list_->SetGraphicsRootShaderResourceView(8, mit->second.meshlets_buf->GetGPUVirtualAddress());
                            cmd_list_->SetGraphicsRootShaderResourceView(9, mit->second.vbuf->GetGPUVirtualAddress());
                            cmd_list_->SetGraphicsRootShaderResourceView(10, mit->second.vidx_buf->GetGPUVirtualAddress());
                            cmd_list_->SetGraphicsRootShaderResourceView(11, mit->second.tidx_buf->GetGPUVirtualAddress());
                            if (albedo_srv != cur_albedo_srv) { cmd_list_->SetGraphicsRootDescriptorTable(15, srvGpuHandle(albedo_srv)); cur_albedo_srv = albedo_srv; }
                            if (norm_srv != cur_norm_srv) { cmd_list_->SetGraphicsRootDescriptorTable(17, srvGpuHandle(norm_srv)); cur_norm_srv = norm_srv; }
                            if (rough_srv != cur_rough_srv) { cmd_list_->SetGraphicsRootDescriptorTable(18, srvGpuHandle(rough_srv)); cur_rough_srv = rough_srv; }
                            cl6->DispatchMesh((mcnt + 31u) / 32u, 1u, 1u);
                            continue;
                        }
                    }
                }

                if (d.use_meshlet_shader) {
                    auto mit = meshlet_cache_.find(ml_key);
                    if (mit != meshlet_cache_.end() && !mit->second.cpu.meshlets.empty()) {
                        ++meshlet_draws;
                        meshlet_groups += static_cast<uint32_t>(std::max<size_t>(1u, mit->second.cpu.meshlets.size()));
                        if (d.custom_shader_id.IsValid()) ++meshlet_custom;
                    }
                }

                if (bound_meshlet_rs) {
                    bindGfxRootStatic();
                    bound_meshlet_rs = false;
                    cur_draw_pso = nullptr;
                    cur_albedo_srv = cur_norm_srv = cur_rough_srv = UINT_MAX;
                }

                recordPso(reinterpret_cast<uintptr_t>(draw_pso));
                ++submitted_draws;
                if (draw_pso != cur_draw_pso) {
                    cmd_list_->SetPipelineState(draw_pso);
                    cur_draw_pso = draw_pso;
                }

                if (it->second.vb.Get() != cur_vb) {
                    D3D12_VERTEX_BUFFER_VIEW vbv{it->second.vb->GetGPUVirtualAddress(),
                                                 static_cast<UINT>(sizeof(GpuVertex) * it->second.vertex_count),
                                                 static_cast<UINT>(sizeof(GpuVertex))};
                    cmd_list_->IASetVertexBuffers(0, 1, &vbv);
                    cur_vb = it->second.vb.Get();
                }
                if (it->second.ib.Get() != cur_ib) {
                    D3D12_INDEX_BUFFER_VIEW ibv{it->second.ib->GetGPUVirtualAddress(),
                                                static_cast<UINT>(it->second.index_stride * it->second.index_count),
                                                it->second.index_format};
                    cmd_list_->IASetIndexBuffer(&ibv);
                    cur_ib = it->second.ib.Get();
                }
                cmd_list_->SetGraphicsRootConstantBufferView(1, draw_cb_ring_s->GetGPUVirtualAddress() + i * draw_stride);

                if (albedo_srv != cur_albedo_srv) { cmd_list_->SetGraphicsRootDescriptorTable(3, srvGpuHandle(albedo_srv)); cur_albedo_srv = albedo_srv; }
                if (norm_srv != cur_norm_srv) { cmd_list_->SetGraphicsRootDescriptorTable(5, srvGpuHandle(norm_srv)); cur_norm_srv = norm_srv; }
                if (rough_srv != cur_rough_srv) { cmd_list_->SetGraphicsRootDescriptorTable(6, srvGpuHandle(rough_srv)); cur_rough_srv = rough_srv; }
                if (d.custom_shader_id.IsValid()) {
                    for (uint32_t k = 0; k < 4u; ++k) {
                        uint32_t msrv = white_srv_index_;
                        const Uuid7 mid = d.custom_texture_ids[1u + k];
                        if (mid.IsValid()) { auto tit = texture_cache_.find(mid); if (tit != texture_cache_.end()) msrv = tit->second.srv_index; }
                        cmd_list_->SetGraphicsRootDescriptorTable(19u + k, srvGpuHandle(msrv));
                    }
                }

                uint32_t icount = (d.index_count > 0 && d.first_index + d.index_count <= it->second.index_count)
                    ? d.index_count : it->second.index_count;
                uint32_t fidx = (d.first_index + icount <= it->second.index_count) ? d.first_index : 0u;
                if (use_inst) {
                    cmd_list_->SetGraphicsRootShaderResourceView(
                        7, inst_buf->GetGPUVirtualAddress() + draw_inst_offsets[i] * sizeof(GpuMat4));
                    cmd_list_->DrawIndexedInstanced(icount, d.instance_count, fidx, 0, 0);
                } else {
                    cmd_list_->DrawIndexedInstanced(icount, 1, fidx, 0, 0);
                }
            }
            if (bound_meshlet_rs) {
                bindGfxRootStatic();
            }
        };
        drawSubset(false);

        if (use_hdr_post) {
            // Pass 2b-RT: Phase 1 Hardware RT Soft Area Sun Shadows + ReSTIR Direct Illumination (resolved BEFORE translucent glass/water)
            if ((run_rt_soft_sun || run_restir_di) && rt_direct_rs_ && rt_direct_cb_s) {
                constexpr D3D12_RESOURCE_STATES kSR = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                const int ts_rtd = tsBegin("RT_DirectShadows_ReSTIR_DI");
                D3D12_RESOURCE_BARRIER toRead[5]{};
                UINT toReadCnt = 0u;
                toRead[toReadCnt++] = MakeTransition(hdr_color_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kSR);
                toRead[toReadCnt++] = MakeTransition(normal_rough_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kSR);
                toRead[toReadCnt++] = MakeTransition(albedo_metal_rt_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kSR);
                if (has_sun_direct) toRead[toReadCnt++] = MakeTransition(sun_direct_rt_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kSR);
                toRead[toReadCnt++] = MakeTransition(offscreen_depth_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, kSR);
                cmd_list_->ResourceBarrier(toReadCnt, toRead);

                const UINT fw = static_cast<UINT>(width_), fh = static_cast<UINT>(height_);
                const UINT hw = static_cast<UINT>(std::max(1, width_ / 2)), hh = static_cast<UINT>(std::max(1, height_ / 2));
                const bool reset_hist = !rt_temporal_valid_ || camera_cut;
                const uint32_t cur_sun = 1u - rt_sun_hist_idx_;
                const uint32_t prev_sun = rt_sun_hist_idx_;
                const uint32_t cur_di = 1u - rt_restir_di_hist_idx_;
                const uint32_t prev_di = rt_restir_di_hist_idx_;
                const bool use_inplace_resolve = can_inplace_resolve;

                // Upload 4 distinct 256B CB slots matching HLSL RtDirectParamsCB (b29):
                // [0]=sun trace, [1]=sun denoise, [2]=restir di (temporal/spatial/denoise), [3]=resolve
                const bool temporal_on = !camera_cut;
                const uint32_t sun_flags = (rt_tlas_has_masked_ ? 1u : 0u) |
                                           (((aaa_flags & 2048u) != 0u && vsm_page_table_tex_ && vsm_physical_atlas_) ? 2u : 0u);
                uint8_t* dp = nullptr;
                if (SUCCEEDED(rt_direct_cb_s->Map(0, nullptr, reinterpret_cast<void**>(&dp))) && dp) {
                    RtDirectParamsDX12 p0{{static_cast<uint32_t>(cur_frame), restir_light_count_, sun_flags, temporal_on ? 1u : 0u},
                                          {rt_sun_tan_half_angle_, 13500.0f, 17500.0f, 18000.0f}};
                    RtDirectParamsDX12 p1 = p0; p1.u0[2] = (reset_hist || !rt_sun_hist_valid_) ? 1u : 0u; p1.u0[3] = temporal_on ? 1u : 0u;
                    RtDirectParamsDX12 p2 = p0; p2.u0[2] = ((reset_hist || !rt_restir_di_hist_valid_) ? 1u : 0u) | (rt_tlas_has_masked_ ? 2u : 0u); p2.u0[3] = 5u;
                    RtDirectParamsDX12 p3 = p0; p3.u0[2] = (run_rt_soft_sun ? 1u : 0u) | (run_restir_di ? 2u : 0u) | (use_inplace_resolve ? 4u : 0u); p3.u0[3] = 0u;
                    std::memcpy(dp + 0u,   &p0, sizeof(p0));
                    std::memcpy(dp + 256u, &p1, sizeof(p1));
                    std::memcpy(dp + 512u, &p2, sizeof(p2));
                    std::memcpy(dp + 768u, &p3, sizeof(p3));
                    rt_direct_cb_s->Unmap(0, nullptr);
                }

                cmd_list_->SetComputeRootSignature(rt_direct_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootConstantBufferView(1, vsm_cb_s ? vsm_cb_s->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(3, rt_tlas_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(4, rt_inst_meta_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(5, rt_inst_geom_buf_ ? rt_inst_geom_buf_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(6, restir_lights_s ? restir_lights_s->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(hdr_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(8, srvGpuHandle(normal_rough_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(9, srvGpuHandle(offscreen_depth_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(10, srvGpuHandle(albedo_metal_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(11, srvGpuHandle(has_sun_direct ? sun_direct_srv_index_ : zero_hdr_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(12, srvGpuHandle(shadow_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(13, srvGpuHandle(vsm_page_table_srv_index_ ? vsm_page_table_srv_index_ : default_r32u_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(14, srvGpuHandle(vsm_atlas_srv_index_ ? vsm_atlas_srv_index_ : default_depth_srv_index_));

                uint32_t final_sun_srv = white_srv_index_;
                if (run_rt_soft_sun) {
                    D3D12_RESOURCE_BARRIER sunPre[3]{};
                    UINT sunPreCnt = 0u;
                    sunPre[sunPreCnt++] = MakeTransition(rt_sun_raw_.Get(), kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    if (vsm_page_table_tex_) sunPre[sunPreCnt++] = MakeTransition(vsm_page_table_tex_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, kSR);
                    if (vsm_physical_atlas_) sunPre[sunPreCnt++] = MakeTransition(vsm_physical_atlas_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, kSR);
                    cmd_list_->ResourceBarrier(sunPreCnt, sunPre);
                    cmd_list_->SetComputeRootConstantBufferView(2, rt_direct_cb_s->GetGPUVirtualAddress() + 0u);
                    cmd_list_->SetComputeRootDescriptorTable(19, srvGpuHandle(rt_sun_raw_uav_));
                    cmd_list_->SetPipelineState(rt_soft_sun_pso_.Get());
                    cmd_list_->Dispatch((fw + 7u) / 8u, (fh + 7u) / 8u, 1u);

                    D3D12_RESOURCE_BARRIER dBar[4]{};
                    UINT dBarCnt = 0u;
                    dBar[dBarCnt++] = MakeTransition(rt_sun_raw_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR);
                    dBar[dBarCnt++] = MakeTransition(rt_sun_denoise_[cur_sun].Get(), kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    if (vsm_page_table_tex_) dBar[dBarCnt++] = MakeTransition(vsm_page_table_tex_.Get(), kSR, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    if (vsm_physical_atlas_) dBar[dBarCnt++] = MakeTransition(vsm_physical_atlas_.Get(), kSR, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    cmd_list_->ResourceBarrier(dBarCnt, dBar);
                    cmd_list_->SetComputeRootConstantBufferView(2, rt_direct_cb_s->GetGPUVirtualAddress() + 256u);
                    cmd_list_->SetComputeRootDescriptorTable(15, srvGpuHandle(rt_sun_raw_srv_));
                    cmd_list_->SetComputeRootDescriptorTable(16, srvGpuHandle(rt_sun_hist_valid_ ? rt_sun_denoise_srv_[prev_sun] : rt_sun_raw_srv_));
                    cmd_list_->SetComputeRootDescriptorTable(19, srvGpuHandle(rt_sun_denoise_uav_[cur_sun]));
                    cmd_list_->SetPipelineState(rt_soft_sun_denoise_pso_.Get());
                    cmd_list_->Dispatch((fw + 7u) / 8u, (fh + 7u) / 8u, 1u);
                    auto dDone = MakeTransition(rt_sun_denoise_[cur_sun].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR);
                    cmd_list_->ResourceBarrier(1, &dDone);
                    rt_sun_hist_idx_ = cur_sun;
                    rt_sun_hist_valid_ = true;
                    final_sun_srv = rt_sun_denoise_srv_[cur_sun];
                } else {
                    rt_sun_hist_valid_ = false;
                }

                uint32_t final_di_srv = zero_hdr_srv_index_;
                if (run_restir_di) {
                    const UINT hgx = (hw + 7u) / 8u, hgy = (hh + 7u) / 8u;
                    const UINT fgx = (static_cast<UINT>(width_) + 7u) / 8u, fgy = (static_cast<UINT>(height_) + 7u) / 8u;
                    auto rU = MakeTransition(rt_restir_di_res_[cur_di].Get(), kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cmd_list_->ResourceBarrier(1, &rU);
                    cmd_list_->SetComputeRootConstantBufferView(2, rt_direct_cb_s->GetGPUVirtualAddress() + 512u);
                    cmd_list_->SetComputeRootDescriptorTable(17, srvGpuHandle(rt_restir_di_res_srv_[prev_di]));
                    cmd_list_->SetComputeRootDescriptorTable(20, srvGpuHandle(rt_restir_di_res_uav_[cur_di]));
                    cmd_list_->SetPipelineState(rt_restir_di_temp_pso_.Get());
                    cmd_list_->Dispatch(hgx, hgy, 1u);

                    D3D12_RESOURCE_BARRIER sBar[2] = {
                        MakeTransition(rt_restir_di_res_[cur_di].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR),
                        MakeTransition(rt_restir_di_raw_.Get(), kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    };
                    cmd_list_->ResourceBarrier(2, sBar);
                    cmd_list_->SetComputeRootDescriptorTable(17, srvGpuHandle(rt_restir_di_res_srv_[cur_di]));
                    cmd_list_->SetComputeRootDescriptorTable(21, srvGpuHandle(rt_restir_di_raw_uav_));
                    cmd_list_->SetPipelineState(rt_restir_di_spatial_pso_.Get());
                    cmd_list_->Dispatch(hgx, hgy, 1u);

                    D3D12_RESOURCE_BARRIER nBar[2] = {
                        MakeTransition(rt_restir_di_raw_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR),
                        MakeTransition(rt_restir_di_denoise_[cur_di].Get(), kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    };
                    cmd_list_->ResourceBarrier(2, nBar);
                    cmd_list_->SetComputeRootDescriptorTable(18, srvGpuHandle(rt_restir_di_raw_srv_));
                    cmd_list_->SetComputeRootDescriptorTable(16, srvGpuHandle(rt_restir_di_denoise_srv_[prev_di]));
                    cmd_list_->SetComputeRootDescriptorTable(21, srvGpuHandle(rt_restir_di_denoise_uav_[cur_di]));
                    cmd_list_->SetPipelineState(rt_restir_di_denoise_pso_.Get());
                    cmd_list_->Dispatch(fgx, fgy, 1u);
                    auto nDone = MakeTransition(rt_restir_di_denoise_[cur_di].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR);
                    cmd_list_->ResourceBarrier(1, &nDone);
                    rt_restir_di_hist_idx_ = cur_di;
                    rt_restir_di_hist_valid_ = true;
                    final_di_srv = rt_restir_di_denoise_srv_[cur_di];
                } else {
                    rt_restir_di_hist_valid_ = false;
                }

                // Resolve deferred sun_direct * rt_sun_vis + restir_di (Issue #156: in-place UAV resolve eliminates 16.6 MB hdr_resolve_tmp_ + CopyResource!)
                if (use_inplace_resolve) {
                    auto hdrToU = MakeTransition(hdr_color_.Get(), kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cmd_list_->ResourceBarrier(1, &hdrToU);
                    cmd_list_->SetComputeRootConstantBufferView(2, rt_direct_cb_s->GetGPUVirtualAddress() + 768u);
                    cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(zero_hdr_srv_index_));
                    cmd_list_->SetComputeRootDescriptorTable(15, srvGpuHandle(final_sun_srv));
                    cmd_list_->SetComputeRootDescriptorTable(18, srvGpuHandle(final_di_srv));
                    cmd_list_->SetComputeRootDescriptorTable(21, srvGpuHandle(hdr_uav_index_));
                    cmd_list_->SetPipelineState(rt_direct_resolve_pso_.Get());
                    cmd_list_->Dispatch((fw + 7u) / 8u, (fh + 7u) / 8u, 1u);

                    D3D12_RESOURCE_BARRIER backToRt[5]{};
                    UINT backCnt = 0u;
                    backToRt[backCnt++] = MakeTransition(hdr_color_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    backToRt[backCnt++] = MakeTransition(normal_rough_.Get(), kSR, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    backToRt[backCnt++] = MakeTransition(albedo_metal_rt_.Get(), kSR, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if (has_sun_direct) backToRt[backCnt++] = MakeTransition(sun_direct_rt_.Get(), kSR, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    backToRt[backCnt++] = MakeTransition(offscreen_depth_.Get(), kSR, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                    cmd_list_->ResourceBarrier(backCnt, backToRt);
                } else if (hdr_resolve_tmp_) {
                    auto resU = MakeTransition(hdr_resolve_tmp_.Get(), kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cmd_list_->ResourceBarrier(1, &resU);
                    cmd_list_->SetComputeRootConstantBufferView(2, rt_direct_cb_s->GetGPUVirtualAddress() + 768u);
                    cmd_list_->SetComputeRootDescriptorTable(15, srvGpuHandle(final_sun_srv));
                    cmd_list_->SetComputeRootDescriptorTable(18, srvGpuHandle(final_di_srv));
                    cmd_list_->SetComputeRootDescriptorTable(21, srvGpuHandle(hdr_resolve_tmp_uav_));
                    cmd_list_->SetPipelineState(rt_direct_resolve_pso_.Get());
                    cmd_list_->Dispatch((fw + 7u) / 8u, (fh + 7u) / 8u, 1u);

                    D3D12_RESOURCE_BARRIER cpPre[2] = {
                        MakeTransition(hdr_resolve_tmp_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        MakeTransition(hdr_color_.Get(), kSR, D3D12_RESOURCE_STATE_COPY_DEST),
                    };
                    cmd_list_->ResourceBarrier(2, cpPre);
                    cmd_list_->CopyResource(hdr_color_.Get(), hdr_resolve_tmp_.Get());
                    D3D12_RESOURCE_BARRIER backToRt[6]{};
                    UINT backCnt = 0u;
                    backToRt[backCnt++] = MakeTransition(hdr_resolve_tmp_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kSR);
                    backToRt[backCnt++] = MakeTransition(hdr_color_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    backToRt[backCnt++] = MakeTransition(normal_rough_.Get(), kSR, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    backToRt[backCnt++] = MakeTransition(albedo_metal_rt_.Get(), kSR, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if (has_sun_direct) backToRt[backCnt++] = MakeTransition(sun_direct_rt_.Get(), kSR, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    backToRt[backCnt++] = MakeTransition(offscreen_depth_.Get(), kSR, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                    cmd_list_->ResourceBarrier(backCnt, backToRt);
                } else {
                    D3D12_RESOURCE_BARRIER backToRt[5]{};
                    UINT backCnt = 0u;
                    backToRt[backCnt++] = MakeTransition(hdr_color_.Get(), kSR, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    backToRt[backCnt++] = MakeTransition(normal_rough_.Get(), kSR, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    backToRt[backCnt++] = MakeTransition(albedo_metal_rt_.Get(), kSR, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if (has_sun_direct) backToRt[backCnt++] = MakeTransition(sun_direct_rt_.Get(), kSR, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    backToRt[backCnt++] = MakeTransition(offscreen_depth_.Get(), kSR, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                    cmd_list_->ResourceBarrier(backCnt, backToRt);
                }

                // Restore graphics root sig + 4 MRTs for translucent draws & particles
                D3D12_CPU_DESCRIPTOR_HANDLE hdr_mrts[4] = {hdr_rtv, nr_rtv, am_rtv, sun_dir_rtv};
                cmd_list_->OMSetRenderTargets(4, hdr_mrts, FALSE, &dsv_handle);
                bindGfxRootStatic();
                tsEnd(ts_rtd);
            } else {
                rt_sun_hist_valid_ = false;
                rt_restir_di_hist_valid_ = false;
            }
            // Phase 2: Copy lit HDR & depth before translucent draws so water/glass refraction sees full sunlit scene!
            bool has_trans_dx = false;
            for (size_t i = 0; i < draws.size(); ++i) {
                if (draws[i].translucent && draw_visible[i]) { has_trans_dx = true; break; }
            }
            bool bound_trans_copies = false;
            if (has_trans_dx && hdr_color_ && offscreen_depth_) {
                if (!scene_color_copy_ || !scene_depth_copy_) {
                    auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
                    D3D12_RESOURCE_DESC scd = hdr_color_->GetDesc();
                    scd.Flags = D3D12_RESOURCE_FLAG_NONE;
                    device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &scd,
                                                     D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&scene_color_copy_));
                    if (scene_color_copy_) {
                        if (scene_color_copy_srv_ == 0u) scene_color_copy_srv_ = next_srv_index_++;
                        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
                        sd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                        sd.Texture2D.MipLevels = 1;
                        D3D12_CPU_DESCRIPTOR_HANDLE sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                        sh.ptr += static_cast<SIZE_T>(scene_color_copy_srv_) * srv_step_;
                        device_->CreateShaderResourceView(scene_color_copy_.Get(), &sd, sh);
                    }
                    D3D12_RESOURCE_DESC sdd = offscreen_depth_->GetDesc();
                    sdd.Flags = D3D12_RESOURCE_FLAG_NONE;
                    device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &sdd,
                                                     D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&scene_depth_copy_));
                    if (scene_depth_copy_) {
                        if (scene_depth_copy_srv_ == 0u) scene_depth_copy_srv_ = next_srv_index_++;
                        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
                        sd.Format = DXGI_FORMAT_R32_FLOAT;
                        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                        sd.Texture2D.MipLevels = 1;
                        D3D12_CPU_DESCRIPTOR_HANDLE sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                        sh.ptr += static_cast<SIZE_T>(scene_depth_copy_srv_) * srv_step_;
                        device_->CreateShaderResourceView(scene_depth_copy_.Get(), &sd, sh);
                    }
                }
                if (scene_color_copy_ && scene_depth_copy_ && scene_color_copy_srv_ && scene_depth_copy_srv_) {
                    D3D12_RESOURCE_BARRIER preCopy[4] = {
                        MakeTransition(hdr_color_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        MakeTransition(scene_color_copy_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                        MakeTransition(offscreen_depth_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        MakeTransition(scene_depth_copy_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                    };
                    cmd_list_->ResourceBarrier(4, preCopy);
                    cmd_list_->CopyResource(scene_color_copy_.Get(), hdr_color_.Get());
                    cmd_list_->CopyResource(scene_depth_copy_.Get(), offscreen_depth_.Get());
                    D3D12_RESOURCE_BARRIER postCopy[4] = {
                        MakeTransition(hdr_color_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                        MakeTransition(scene_color_copy_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                        MakeTransition(offscreen_depth_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE),
                        MakeTransition(scene_depth_copy_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    };
                    cmd_list_->ResourceBarrier(4, postCopy);
                    cmd_list_->SetGraphicsRootDescriptorTable(14, srvGpuHandle(scene_depth_copy_srv_));
                    cmd_list_->SetGraphicsRootDescriptorTable(27, srvGpuHandle(scene_color_copy_srv_));
                    bound_trans_copies = true;
                }
            }
            drawSubset(true);
            if (bound_trans_copies) {
                cmd_list_->SetGraphicsRootDescriptorTable(14, srvGpuHandle(default_depth_srv_index_));
                cmd_list_->SetGraphicsRootDescriptorTable(27, srvGpuHandle(zero_hdr_srv_index_));
            }
            // Pass 2a2: GPU Particle Billboard Rendering (active when SimulateGpuParticles populated gpu_particles_buf_)
            if (gpu_particle_count_ > 0u && gpu_particles_buf_) EnsureParticlePipelines();
            if (gpu_particle_count_ > 0u && gpu_particles_buf_ && particle_billboard_rs_ && particle_billboard_pso_) {
                const int ts_pb = tsBegin("GpuParticleBillboards");
                auto pToSrv = MakeTransition(gpu_particles_buf_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &pToSrv);
                cmd_list_->OMSetRenderTargets(1, &hdr_rtv, FALSE, &dsv_handle);
                cmd_list_->SetGraphicsRootSignature(particle_billboard_rs_.Get());
                cmd_list_->SetPipelineState(particle_billboard_pso_.Get());
                cmd_list_->SetGraphicsRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetGraphicsRootShaderResourceView(1, gpu_particles_buf_->GetGPUVirtualAddress());
                cmd_list_->DrawInstanced(6u, gpu_particle_count_, 0u, 0u);
                auto pToSrc = MakeTransition(gpu_particles_buf_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd_list_->ResourceBarrier(1, &pToSrc);
                cmd_list_->SetGraphicsRootSignature(gfx_root_sig_.Get());
                cmd_list_->SetGraphicsRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                tsEnd(ts_pb);
            }
            tsEnd(ts_geom);

            // Transition HDR MRT + depth for compute & fullscreen post passes
            D3D12_RESOURCE_BARRIER hdrToRead[5]{};
            UINT hdr_b_cnt = 0u;
            hdrToRead[hdr_b_cnt++] = MakeTransition(hdr_color_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            hdrToRead[hdr_b_cnt++] = MakeTransition(normal_rough_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            hdrToRead[hdr_b_cnt++] = MakeTransition(albedo_metal_rt_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            if (has_sun_direct) {
                hdrToRead[hdr_b_cnt++] = MakeTransition(sun_direct_rt_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            }
            hdrToRead[hdr_b_cnt++] = MakeTransition(offscreen_depth_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            cmd_list_->ResourceBarrier(hdr_b_cnt, hdrToRead);

            // Pass 2b: Real 5-mip GPU Hi-Z Depth Pyramid
            if (hiz_tex_ && hiz_rs_ && hiz_mip0_pso_ && hiz_down_pso_) {
                const int ts_hiz = tsBegin("HiZPyramid");
                auto hzToUav = MakeTransition(hiz_tex_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &hzToUav);
                cmd_list_->SetComputeRootSignature(hiz_rs_.Get());
                cmd_list_->SetPipelineState(hiz_mip0_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(0, srvGpuHandle(offscreen_depth_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(2, srvGpuHandle(hiz_mip_uav_[0]));
                cmd_list_->Dispatch((static_cast<UINT>(width_) + 15u) / 16u, (static_cast<UINT>(height_) + 15u) / 16u, 1u);
                cmd_list_->SetPipelineState(hiz_down_pso_.Get());
                for (UINT m = 1u; m < 5u; ++m) {
                    auto prevToSr = MakeSubresTransition(hiz_tex_.Get(), m - 1u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    cmd_list_->ResourceBarrier(1, &prevToSr);
                    UINT mw = std::max(1u, static_cast<UINT>(width_) >> m);
                    UINT mh = std::max(1u, static_cast<UINT>(height_) >> m);
                    cmd_list_->SetComputeRootDescriptorTable(1, srvGpuHandle(hiz_mip_srv_[m - 1u]));
                    cmd_list_->SetComputeRootDescriptorTable(2, srvGpuHandle(hiz_mip_uav_[m]));
                    cmd_list_->Dispatch((mw + 15u) / 16u, (mh + 15u) / 16u, 1u);
                }
                auto lastToSr = MakeSubresTransition(hiz_tex_.Get(), 4u, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &lastToSr);
                tsEnd(ts_hiz);
            }

            // Pass 2c: Real 128x72x48 3D Froxel Volumetric Fog (lazy allocation #156 + lazy PSO #146)
            if ((aaa_flags & 128u) != 0u) {
                EnsureFroxelPipelines();
                EnsureFroxelResources();
            }
            const bool run_froxels = ((aaa_flags & 128u) != 0u) && froxel_rs_ && froxel_inject_pso_ && froxel_integrate_pso_ && froxel_scatter_tex_ && froxel_accum_tex_;
            if (run_froxels) {
                const int ts_frox = tsBegin("VolumetricFogFroxels");
                cmd_list_->SetComputeRootSignature(froxel_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                auto fsToUav = MakeTransition(froxel_scatter_tex_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &fsToUav);
                cmd_list_->SetPipelineState(froxel_inject_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(2, srvGpuHandle(froxel_scatter_uav_index_));
                cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(shadow_srv_index_));
                cmd_list_->Dispatch(16u, 9u, 12u);
                D3D12_RESOURCE_BARRIER fbs[2] = {
                    MakeTransition(froxel_scatter_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    MakeTransition(froxel_accum_tex_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                };
                cmd_list_->ResourceBarrier(2, fbs);
                cmd_list_->SetPipelineState(froxel_integrate_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(1, srvGpuHandle(froxel_scatter_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(3, srvGpuHandle(froxel_accum_uav_index_));
                cmd_list_->Dispatch(16u, 9u, 1u);
                auto faToPsr = MakeTransition(froxel_accum_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &faToPsr);
                tsEnd(ts_frox);
            }

            // Pass 2b2: VSM GPU Page Marking (cadenced every 4th frame at 2x2 stride, per-slot readback #157)
            if (vsm_mark_tick && vsm_zero_req_buf_ && vsm_page_req_rb_s) {
                const int ts_vm = tsBegin("VSM_MarkPages");
                auto rToCd = MakeTransition(vsm_page_req_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd_list_->ResourceBarrier(1, &rToCd);
                cmd_list_->CopyBufferRegion(vsm_page_req_buf_.Get(), 0, vsm_zero_req_buf_.Get(), 0, 65536u * sizeof(uint32_t));
                auto rToU = MakeTransition(vsm_page_req_buf_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &rToU);
                cmd_list_->SetComputeRootSignature(vsm_mark_rs_.Get());
                cmd_list_->SetPipelineState(vsm_mark_pso_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootConstantBufferView(1, vsm_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(2, srvGpuHandle(offscreen_depth_srv_index_));
                cmd_list_->SetComputeRootUnorderedAccessView(3, vsm_page_req_buf_->GetGPUVirtualAddress());
                const UINT vmw = (static_cast<UINT>(width_) + 1u) / 2u;
                const UINT vmh = (static_cast<UINT>(height_) + 1u) / 2u;
                cmd_list_->Dispatch((vmw + 7u) / 8u, (vmh + 7u) / 8u, 1u);
                auto rToSrc = MakeTransition(vsm_page_req_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd_list_->ResourceBarrier(1, &rToSrc);
                cmd_list_->CopyBufferRegion(vsm_page_req_rb_s.Get(), 0, vsm_page_req_buf_.Get(), 0, 65536u * sizeof(uint32_t));
                auto rBack = MakeTransition(vsm_page_req_buf_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &rBack);
                vsm_req_rb_valid_[slot] = true;
                vsm_last_written_slot_ = slot;
                tsEnd(ts_vm);
            }

            // Pass 2c2: Live DXR 1.1 Inline RayQuery + ReSTIR GI + 2-Pass SVGF Denoiser + Half-Res Sharp Reflections & Sky Occlusion
            constexpr D3D12_RESOURCE_STATES kRtSR = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            uint32_t active_rt_gi_srv = zero_hdr_srv_index_;
            uint32_t active_rt_refl_ao_srv = white_srv_index_;
            float rt_gi_weight = 0.0f;
            const bool want_rt_pass = ((aaa_flags & 64u) != 0u) && rt_tlas_ != nullptr && rt_inst_meta_buf_ != nullptr;
            const bool want_rt_multibounce = ((aaa_flags & 512u) != 0u);
            const bool want_rt_restir = want_rt_multibounce && ((aaa_flags & 8192u) != 0u);
            const bool want_rt_basic = want_rt_pass && !want_rt_multibounce && ((aaa_flags & kRhiAaaFlagRtDiffuseFillPreserve) == 0u);
            if (want_rt_pass) {
                EnsureRtTargets(want_rt_restir);
                if (want_rt_basic) EnsureRtBasicPipeline();
            }
            const bool run_refl_ao_ready = rt_refl_ao_pso_ && rt_refl_ao_denoise_pso_ && rt_refl_ao_raw_ &&
                                           rt_refl_ao_hist_[0] && rt_refl_ao_hist_[1];
            const bool preserve_low_gi_ready = !want_rt_multibounce && ((aaa_flags & kRhiAaaFlagRtDiffuseFillPreserve) != 0u) && run_refl_ao_ready;
            const bool trace_pso_ready = preserve_low_gi_ready || (want_rt_multibounce ? (rt_multibounce_pso_ != nullptr) : (rt_basic_pso_ != nullptr));
            const bool run_rt = want_rt_pass && rt_rs_ && rt_svgf_rs_ && trace_pso_ready &&
                                rt_svgf_temporal_pso_ && rt_svgf_atrous_pso_ && svgf_cb_ring_s && rt_raw_tex_ &&
                                rt_svgf_hist_[0] && rt_svgf_hist_[1] && rt_svgf_moments_[0] && rt_svgf_moments_[1] && rt_svgf_ping_tex_;
            const int rt_div = (rt_res_divisor_ >= 4u) ? 4 : 2;
            const UINT rhw_cur = static_cast<UINT>(std::max(1, width_ / rt_div));
            const UINT rhh_cur = static_cast<UINT>(std::max(1, height_ / rt_div));
            last_rt_pass_enabled_ = run_rt;
            last_rt_internal_w_ = run_rt ? rhw_cur : 0u;
            last_rt_internal_h_ = run_rt ? rhh_cur : 0u;
            if (run_rt) {
                const int ts_rt = tsBegin("HardwareRayTracing");
                const UINT rtw = static_cast<UINT>(std::max(1, width_ / 4));
                const UINT rth = static_cast<UINT>(std::max(1, height_ / 4));
                const UINT rgx = (rtw + 7u) / 8u, rgy = (rth + 7u) / 8u;
                const bool run_refl_ao = run_refl_ao_ready;
                const bool preserve_low_gi = preserve_low_gi_ready;
                const bool has_diffuse_gi = want_rt_multibounce || preserve_low_gi;
                const float frame_seed_nz = static_cast<float>(std::max<uint64_t>(cur_frame, 1u));
                const float trace_seed = camera_cut ? 0.0f : frame_seed_nz;
                const bool gbuf_hist_ok = rt_prev_gbuf_valid_ && !camera_cut && (rt_prev_depth_ != nullptr) && (rt_prev_normal_ != nullptr);
                const float refl_ao_seed = (rt_refl_ao_valid_ && gbuf_hist_ok) ? frame_seed_nz : 0.0f;
                const float restir_seed  = (rt_restir_valid_ && gbuf_hist_ok) ? frame_seed_nz : 0.0f;
                const float svgf_seed    = (rt_temporal_valid_ && gbuf_hist_ok) ? frame_seed_nz : 0.0f;
                // Populate distinct 256B CB slots: [0]=RT trace, [1..3]=atrous steps, [4]=refl_ao denoise, [5]=ReSTIR temporal, [6]=SVGF temporal
                uint8_t* sp = nullptr;
                if (SUCCEEDED(svgf_cb_ring_s->Map(0, nullptr, reinterpret_cast<void**>(&sp))) && sp) {
                    const float gi_cands_f = static_cast<float>(rt_dispatch_limits_.gi_candidates_per_sample > 0u
                        ? std::clamp(rt_dispatch_limits_.gi_candidates_per_sample, 1u, 2u) : 2u);
                    const float max_refl_f = static_cast<float>(std::min(rt_dispatch_limits_.max_reflection_bounces, 2u));
                    SvgfParamsCBData sc0{{0.08f, 0.05f, 0.85f, trace_seed}, {gi_cands_f, max_refl_f, preserve_low_gi ? 1.0f : 0.0f, 4.0f}};
                    std::memcpy(sp + 0u, &sc0, sizeof(sc0));
                    const float steps[3] = {1.0f, 2.0f, 4.0f};
                    for (int k = 0; k < 3; ++k) {
                        SvgfParamsCBData sck{{0.08f, 0.05f, 0.85f, svgf_seed}, {steps[k], 64.0f, 1.0f, 4.0f}};
                        std::memcpy(sp + static_cast<size_t>(k + 1) * 256u, &sck, sizeof(sck));
                    }
                    SvgfParamsCBData sc_ra{{0.08f, 0.05f, 0.85f, refl_ao_seed}, {gi_cands_f, max_refl_f, preserve_low_gi ? 1.0f : 0.0f, 4.0f}};
                    std::memcpy(sp + 4u * 256u, &sc_ra, sizeof(sc_ra));
                    SvgfParamsCBData sc_re{{0.08f, 0.05f, 0.85f, restir_seed}, {gi_cands_f, max_refl_f, 0.0f, 4.0f}};
                    std::memcpy(sp + 5u * 256u, &sc_re, sizeof(sc_re));
                    SvgfParamsCBData sc_sv{{0.08f, 0.05f, 0.85f, svgf_seed}, {gi_cands_f, max_refl_f, 0.0f, 4.0f}};
                    std::memcpy(sp + 6u * 256u, &sc_sv, sizeof(sc_sv));
                    svgf_cb_ring_s->Unmap(0, nullptr);
                }

                // Step A: Inline RayQuery trace (skipped on Low diffuse-fill preserve where rt_refl_ao_cs populates rt_raw_tex_ with ZERO extra rays!)
                cmd_list_->SetComputeRootSignature(rt_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootConstantBufferView(1, svgf_cb_ring_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(2, srvGpuHandle(hdr_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(3, srvGpuHandle(normal_rough_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(offscreen_depth_srv_index_));
                cmd_list_->SetComputeRootShaderResourceView(5, rt_tlas_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(6, rt_inst_meta_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(rt_raw_uav_));
                cmd_list_->SetComputeRootDescriptorTable(8, srvGpuHandle(rt_raw_uav_));
                cmd_list_->SetComputeRootDescriptorTable(9, srvGpuHandle(ibl_srv_index_));
                cmd_list_->SetComputeRootShaderResourceView(10, rt_inst_geom_buf_ ? rt_inst_geom_buf_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootConstantBufferView(11, surface_cache_cb_s ? surface_cache_cb_s->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(12, srvGpuHandle(probe_sh_srv_base_));
                cmd_list_->SetComputeRootDescriptorTable(13, srvGpuHandle(shadow_srv_index_));
                if (!preserve_low_gi) {
                    auto rawToU = MakeTransition(rt_raw_tex_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cmd_list_->ResourceBarrier(1, &rawToU);
                    cmd_list_->SetPipelineState(want_rt_multibounce ? rt_multibounce_pso_.Get() : rt_basic_pso_.Get());
                    cmd_list_->Dispatch(rgx, rgy, 1u);
                    auto rawToS = MakeTransition(rt_raw_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR);
                    cmd_list_->ResourceBarrier(1, &rawToS);
                }

                const uint32_t prev_d_srv = gbuf_hist_ok ? rt_prev_depth_srv_ : offscreen_depth_srv_index_;
                const uint32_t prev_n_srv = gbuf_hist_ok ? rt_prev_normal_srv_ : normal_rough_srv_index_;

                // Step A2: Adaptive-res (1/rt_res_divisor_) sharp DXR specular reflections + 2-ray sky visibility & near-field cavity AO
                if (run_refl_ao) {
                    const UINT hgx = (rhw_cur + 7u) / 8u, hgy = (rhh_cur + 7u) / 8u;
                    if (preserve_low_gi) {
                        D3D12_RESOURCE_BARRIER raStart[2] = {
                            MakeTransition(rt_refl_ao_raw_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                            MakeTransition(rt_raw_tex_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        };
                        cmd_list_->ResourceBarrier(2, raStart);
                        cmd_list_->SetPipelineState(rt_refl_ao_pso_.Get());
                        cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(rt_raw_uav_));
                        cmd_list_->SetComputeRootDescriptorTable(8, srvGpuHandle(rt_refl_ao_raw_uav_));
                        cmd_list_->Dispatch(hgx, hgy, 1u);
                        auto rawDone = MakeTransition(rt_raw_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR);
                        cmd_list_->ResourceBarrier(1, &rawDone);
                    } else {
                        auto raToU = MakeTransition(rt_refl_ao_raw_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        cmd_list_->ResourceBarrier(1, &raToU);
                        cmd_list_->SetPipelineState(rt_refl_ao_pso_.Get());
                        cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(rt_refl_ao_raw_uav_));
                        cmd_list_->SetComputeRootDescriptorTable(8, srvGpuHandle(rt_refl_ao_raw_uav_));
                        cmd_list_->Dispatch(hgx, hgy, 1u);
                    }
                    const uint32_t prev_ra = rt_refl_ao_idx_;
                    const uint32_t cur_ra = 1u - rt_refl_ao_idx_;
                    D3D12_RESOURCE_BARRIER radBar[2] = {
                        MakeTransition(rt_refl_ao_raw_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR),
                        MakeTransition(rt_refl_ao_hist_[cur_ra].Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    };
                    cmd_list_->ResourceBarrier(2, radBar);
                    cmd_list_->SetComputeRootSignature(rt_svgf_rs_.Get());
                    cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                    cmd_list_->SetComputeRootConstantBufferView(1, svgf_cb_ring_s->GetGPUVirtualAddress() + 4u * 256u);
                    cmd_list_->SetComputeRootDescriptorTable(2, srvGpuHandle(normal_rough_srv_index_));
                    cmd_list_->SetComputeRootDescriptorTable(3, srvGpuHandle(offscreen_depth_srv_index_));
                    cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(rt_refl_ao_raw_srv_));
                    cmd_list_->SetComputeRootDescriptorTable(5, srvGpuHandle((rt_refl_ao_valid_ && gbuf_hist_ok) ? rt_refl_ao_srv_[prev_ra] : rt_refl_ao_raw_srv_));
                    cmd_list_->SetComputeRootDescriptorTable(6, srvGpuHandle(rt_svgf_mom_srv_[rt_svgf_idx_]));
                    cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(rt_refl_ao_uav_[cur_ra]));
                    // Note: u14 (root param 8) is unused by rt_refl_ao_denoise_cs; do NOT bind rt_svgf_mom_uav_ while in kRtSR!
                    cmd_list_->SetComputeRootDescriptorTable(9, srvGpuHandle(prev_d_srv));
                    cmd_list_->SetComputeRootDescriptorTable(10, srvGpuHandle(prev_n_srv));
                    cmd_list_->SetPipelineState(rt_refl_ao_denoise_pso_.Get());
                    cmd_list_->Dispatch(hgx, hgy, 1u);
                    auto radDone = MakeTransition(rt_refl_ao_hist_[cur_ra].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR);
                    cmd_list_->ResourceBarrier(1, &radDone);
                    rt_refl_ao_idx_ = cur_ra;
                    rt_refl_ao_valid_ = true;
                    active_rt_refl_ao_srv = rt_refl_ao_srv_[cur_ra];
                } else {
                    rt_refl_ao_valid_ = false;
                }

                uint32_t cur_rt_srv = rt_raw_srv_;
                cmd_list_->SetComputeRootSignature(rt_svgf_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(2, srvGpuHandle(normal_rough_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(3, srvGpuHandle(offscreen_depth_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(9, srvGpuHandle(prev_d_srv));
                cmd_list_->SetComputeRootDescriptorTable(10, srvGpuHandle(prev_n_srv));

                // Step B: ReSTIR Temporal + Spatial Resampling
                if (want_rt_restir && rt_restir_temporal_pso_ && rt_restir_spatial_pso_ &&
                    rt_restir_hist_[0] && rt_restir_hist_[1] && rt_restir_spatial_tex_) {
                    const uint32_t prev_r = rt_restir_idx_;
                    const uint32_t cur_r = 1u - rt_restir_idx_;
                    auto rToU = MakeTransition(rt_restir_hist_[cur_r].Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cmd_list_->ResourceBarrier(1, &rToU);
                    cmd_list_->SetComputeRootConstantBufferView(1, svgf_cb_ring_s->GetGPUVirtualAddress() + 5u * 256u);
                    cmd_list_->SetPipelineState(rt_restir_temporal_pso_.Get());
                    cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(cur_rt_srv));
                    cmd_list_->SetComputeRootDescriptorTable(5, srvGpuHandle((rt_restir_valid_ && gbuf_hist_ok) ? rt_restir_srv_[prev_r] : cur_rt_srv));
                    cmd_list_->SetComputeRootDescriptorTable(6, srvGpuHandle(rt_svgf_mom_srv_[prev_r]));
                    cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(rt_restir_uav_[cur_r]));
                    // Note: u14 (root param 8) is unused by rt_restir_temporal_cs; do NOT bind rt_svgf_mom_uav_ while in kRtSR!
                    cmd_list_->Dispatch(rgx, rgy, 1u);
                    D3D12_RESOURCE_BARRIER rb2[2] = {
                        MakeTransition(rt_restir_hist_[cur_r].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR),
                        MakeTransition(rt_restir_spatial_tex_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    };
                    cmd_list_->ResourceBarrier(2, rb2);
                    cmd_list_->SetPipelineState(rt_restir_spatial_pso_.Get());
                    cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(rt_restir_srv_[cur_r]));
                    cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(rt_restir_sp_uav_));
                    cmd_list_->Dispatch(rgx, rgy, 1u);
                    auto rsToS = MakeTransition(rt_restir_spatial_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR);
                    cmd_list_->ResourceBarrier(1, &rsToS);
                    cur_rt_srv = rt_restir_sp_srv_;
                    rt_restir_idx_ = cur_r;
                    rt_restir_valid_ = true;
                } else {
                    rt_restir_valid_ = false;
                }

                // Step C: SVGF Temporal + 2-Pass A-Trous Spatial Wavelet Denoiser (shared seamlessly across Low/Medium/High!)
                if (has_diffuse_gi && ((aaa_flags & 1024u) != 0u)) {
                    const uint32_t prev_s = rt_svgf_idx_;
                    const uint32_t cur_s = 1u - rt_svgf_idx_;
                    D3D12_RESOURCE_BARRIER sToU[2] = {
                        MakeTransition(rt_svgf_hist_[cur_s].Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        MakeTransition(rt_svgf_moments_[cur_s].Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    };
                    cmd_list_->ResourceBarrier(2, sToU);
                    cmd_list_->SetComputeRootConstantBufferView(1, svgf_cb_ring_s->GetGPUVirtualAddress() + 6u * 256u);
                    cmd_list_->SetPipelineState(rt_svgf_temporal_pso_.Get());
                    cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(cur_rt_srv));
                    cmd_list_->SetComputeRootDescriptorTable(5, srvGpuHandle((rt_temporal_valid_ && gbuf_hist_ok) ? rt_svgf_srv_[prev_s] : cur_rt_srv));
                    cmd_list_->SetComputeRootDescriptorTable(6, srvGpuHandle(rt_svgf_mom_srv_[prev_s]));
                    cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(rt_svgf_uav_[cur_s]));
                    cmd_list_->SetComputeRootDescriptorTable(8, srvGpuHandle(rt_svgf_mom_uav_[cur_s]));
                    cmd_list_->Dispatch(rgx, rgy, 1u);
                    D3D12_RESOURCE_BARRIER sToS[2] = {
                        MakeTransition(rt_svgf_hist_[cur_s].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR),
                        MakeTransition(rt_svgf_moments_[cur_s].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR),
                    };
                    cmd_list_->ResourceBarrier(2, sToS);

                    cmd_list_->SetPipelineState(rt_svgf_atrous_pso_.Get());
                    // 2-pass A-Trous (step_sz = 1, 2): hist[cur_s] -> ping -> hist[cur_s]
                    auto p0ToU = MakeTransition(rt_svgf_ping_tex_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cmd_list_->ResourceBarrier(1, &p0ToU);
                    cmd_list_->SetComputeRootConstantBufferView(1, svgf_cb_ring_s->GetGPUVirtualAddress() + 1u * 256u);
                    cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(rt_svgf_srv_[cur_s]));
                    cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(rt_svgf_ping_uav_));
                    cmd_list_->Dispatch(rgx, rgy, 1u);
                    D3D12_RESOURCE_BARRIER p1b[2] = {
                        MakeTransition(rt_svgf_ping_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR),
                        MakeTransition(rt_svgf_hist_[cur_s].Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    };
                    cmd_list_->ResourceBarrier(2, p1b);
                    cmd_list_->SetComputeRootConstantBufferView(1, svgf_cb_ring_s->GetGPUVirtualAddress() + 2u * 256u);
                    cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(rt_svgf_ping_srv_));
                    cmd_list_->SetComputeRootDescriptorTable(7, srvGpuHandle(rt_svgf_uav_[cur_s]));
                    cmd_list_->Dispatch(rgx, rgy, 1u);
                    auto h1ToS = MakeTransition(rt_svgf_hist_[cur_s].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR);
                    cmd_list_->ResourceBarrier(1, &h1ToS);
                    cur_rt_srv = rt_svgf_srv_[cur_s];
                    rt_svgf_idx_ = cur_s;
                    rt_temporal_valid_ = true;
                } else {
                    rt_temporal_valid_ = false;
                }

                // Step D: Snapshot half-res depth & normal history for exact next-frame temporal disocclusion (Metal 3 parity, #145)
                if (rt_copy_gbuffer_history_pso_ && rt_prev_depth_ && rt_prev_normal_) {
                    const UINT phw = static_cast<UINT>(std::max(1, width_ / 2));
                    const UINT phh = static_cast<UINT>(std::max(1, height_ / 2));
                    D3D12_RESOURCE_BARRIER cpPre[2] = {
                        MakeTransition(rt_prev_depth_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        MakeTransition(rt_prev_normal_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    };
                    cmd_list_->ResourceBarrier(2, cpPre);
                    // Unbind prev_depth/prev_normal SRVs before binding their UAVs to avoid any simultaneous SRV+UAV hazard
                    cmd_list_->SetComputeRootDescriptorTable(9, srvGpuHandle(default_depth_srv_index_));
                    cmd_list_->SetComputeRootDescriptorTable(10, srvGpuHandle(zero_hdr_srv_index_));
                    cmd_list_->SetComputeRootDescriptorTable(11, srvGpuHandle(rt_prev_depth_uav_));
                    cmd_list_->SetComputeRootDescriptorTable(12, srvGpuHandle(rt_prev_normal_uav_));
                    cmd_list_->SetPipelineState(rt_copy_gbuffer_history_pso_.Get());
                    cmd_list_->Dispatch((phw + 7u) / 8u, (phh + 7u) / 8u, 1u);
                    D3D12_RESOURCE_BARRIER cpPost[2] = {
                        MakeTransition(rt_prev_depth_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR),
                        MakeTransition(rt_prev_normal_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR),
                    };
                    cmd_list_->ResourceBarrier(2, cpPost);
                    rt_prev_gbuf_valid_ = true;
                } else {
                    rt_prev_gbuf_valid_ = false;
                }

                active_rt_gi_srv = cur_rt_srv;
                rt_gi_weight = 1.0f;
                tsEnd(ts_rt);
            } else {
                rt_temporal_valid_ = false;
                rt_restir_valid_ = false;
                rt_refl_ao_valid_ = false;
                rt_prev_gbuf_valid_ = false;
            }

            // Pass 2c3: Sparse Brick SDF GI + 5x5 A-Trous Bilateral Denoiser (when uploaded, lazy targets #156)
            uint32_t active_sparse_gi_srv = zero_hdr_srv_index_;
            float sparse_gi_weight = 0.0f;
            if (has_sparse_sdf_) {
                EnsureSparseSdfGiPipelines();
                EnsureSparseGiTargets();
            }
            const bool run_sparse = has_sparse_sdf_ && sparse_gi_rs_ && sparse_gi_pso_ && sparse_atrous_pso_ &&
                                    sparse_sdf_cb_ && sparse_atrous_cb_s && sparse_gi_uav_tex_ && sparse_gi_ping_tex_ &&
                                    sparse_brick_table_buf_ && sparse_brick_pool_buf_ && sparse_probes_buf_ && sparse_hash_buf_ && sparse_probe_idx_buf_;
            if (run_sparse) {
                const int ts_sg = tsBegin("SparseSdfGI");
                const UINT sgw = static_cast<UINT>(std::max(1, width_ / 2));
                const UINT sgh = static_cast<UINT>(std::max(1, height_ / 2));
                uint8_t* ap = nullptr;
                if (SUCCEEDED(sparse_atrous_cb_s->Map(0, nullptr, reinterpret_cast<void**>(&ap))) && ap) {
                    SparseAtrousCBData a0{{sgw, sgh, 1u, 0u}}, a1{{sgw, sgh, 2u, 0u}};
                    std::memcpy(ap + 0u, &a0, sizeof(a0));
                    std::memcpy(ap + 256u, &a1, sizeof(a1));
                    sparse_atrous_cb_s->Unmap(0, nullptr);
                }
                auto s0ToU = MakeTransition(sparse_gi_uav_tex_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &s0ToU);
                cmd_list_->SetComputeRootSignature(sparse_gi_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootConstantBufferView(1, sparse_sdf_cb_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootConstantBufferView(2, sparse_atrous_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(3, srvGpuHandle(normal_rough_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(4, srvGpuHandle(offscreen_depth_srv_index_));
                cmd_list_->SetComputeRootShaderResourceView(5, sparse_brick_table_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(6, sparse_brick_pool_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(7, sparse_probes_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(8, sparse_hash_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(9, sparse_probe_idx_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(10, srvGpuHandle(zero_hdr_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(11, srvGpuHandle(sparse_gi_uav_));
                cmd_list_->SetPipelineState(sparse_gi_pso_.Get());
                cmd_list_->Dispatch((sgw + 7u) / 8u, (sgh + 7u) / 8u, 1u);

                D3D12_RESOURCE_BARRIER sb1[2] = {
                    MakeTransition(sparse_gi_uav_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR),
                    MakeTransition(sparse_gi_ping_tex_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                };
                cmd_list_->ResourceBarrier(2, sb1);
                cmd_list_->SetPipelineState(sparse_atrous_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(10, srvGpuHandle(sparse_gi_srv_));
                cmd_list_->SetComputeRootDescriptorTable(11, srvGpuHandle(sparse_gi_ping_uav_));
                cmd_list_->Dispatch((sgw + 7u) / 8u, (sgh + 7u) / 8u, 1u);

                D3D12_RESOURCE_BARRIER sb2[2] = {
                    MakeTransition(sparse_gi_ping_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR),
                    MakeTransition(sparse_gi_uav_tex_.Get(), kRtSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                };
                cmd_list_->ResourceBarrier(2, sb2);
                cmd_list_->SetComputeRootConstantBufferView(2, sparse_atrous_cb_s->GetGPUVirtualAddress() + 256u);
                cmd_list_->SetComputeRootDescriptorTable(10, srvGpuHandle(sparse_gi_ping_srv_));
                cmd_list_->SetComputeRootDescriptorTable(11, srvGpuHandle(sparse_gi_uav_));
                cmd_list_->Dispatch((sgw + 7u) / 8u, (sgh + 7u) / 8u, 1u);
                auto sEnd = MakeTransition(sparse_gi_uav_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRtSR);
                cmd_list_->ResourceBarrier(1, &sEnd);
                active_sparse_gi_srv = sparse_gi_srv_;
                sparse_gi_weight = 1.0f;
                tsEnd(ts_sg);
            }

            // Populate PostExtraCB ring slots: [0]=viogi, [1]=down m0->m1, [2]=down m1->m2, [3]=up m2->m1, [4]=up m1->m0
            if (post_ext_cb_s) {
                uint8_t* pep = nullptr;
                if (SUCCEEDED(post_ext_cb_s->Map(0, nullptr, reinterpret_cast<void**>(&pep))) && pep) {
                    const float m0w = static_cast<float>(std::max(1, width_ / 4));
                    const float m0h = static_cast<float>(std::max(1, height_ / 4));
                    const float m1w = static_cast<float>(std::max(1, width_ / 8));
                    const float m1h = static_cast<float>(std::max(1, height_ / 8));
                    const float m2w = static_cast<float>(std::max(1, width_ / 16));
                    const float m2h = static_cast<float>(std::max(1, height_ / 16));
                    PostExtraCBData e0{{0.0f, 0.0f, rt_gi_weight, sparse_gi_weight}};
                    PostExtraCBData e1{{1.0f / m0w, 1.0f / m0h, 0.0f, 0.0f}};
                    PostExtraCBData e2{{1.0f / m1w, 1.0f / m1h, 0.0f, 0.0f}};
                    PostExtraCBData e3{{1.0f / m2w, 1.0f / m2h, 0.0f, 0.0f}};
                    PostExtraCBData e4{{1.0f / m1w, 1.0f / m1h, 0.0f, 0.0f}};
                    std::memcpy(pep + 0u * 256u, &e0, sizeof(e0));
                    std::memcpy(pep + 1u * 256u, &e1, sizeof(e1));
                    std::memcpy(pep + 2u * 256u, &e2, sizeof(e2));
                    std::memcpy(pep + 3u * 256u, &e3, sizeof(e3));
                    std::memcpy(pep + 4u * 256u, &e4, sizeof(e4));
                    post_ext_cb_s->Unmap(0, nullptr);
                }
            }

            // Shared post root signature bindings (includes b4=SdfGiCB & t12=GlobalSDF for 5% DFAO parity, #145)
            const uint32_t active_froxel_srv = (froxel_accum_tex_ && froxel_accum_srv_index_) ? froxel_accum_srv_index_ : default_3d_srv_index_;
            const uint32_t active_sdf_srv = (has_global_sdf_ && global_sdf_tex_ && global_sdf_srv_index_) ? global_sdf_srv_index_ : default_3d_srv_index_;
            auto bindPostRootShared = [&]() {
                cmd_list_->SetGraphicsRootSignature(post_root_sig_.Get());
                cmd_list_->SetGraphicsRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetGraphicsRootDescriptorTable(2, srvGpuHandle(normal_rough_srv_index_));
                cmd_list_->SetGraphicsRootDescriptorTable(3, srvGpuHandle(offscreen_depth_srv_index_));
                if (ae_state_buf_) cmd_list_->SetGraphicsRootShaderResourceView(7, ae_state_buf_->GetGPUVirtualAddress());
                cmd_list_->SetGraphicsRootDescriptorTable(8, srvGpuHandle(active_froxel_srv));
                cmd_list_->SetGraphicsRootDescriptorTable(9, srvGpuHandle(active_rt_gi_srv));
                if (post_ext_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(10, post_ext_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetGraphicsRootDescriptorTable(11, srvGpuHandle(active_sparse_gi_srv));
                if (clouds_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(12, clouds_cb_s->GetGPUVirtualAddress());
                if (fluid_vol_cb_s) cmd_list_->SetGraphicsRootConstantBufferView(13, fluid_vol_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetGraphicsRootDescriptorTable(14, srvGpuHandle((has_fluid_ && fluid_dens_srv_[0]) ? fluid_dens_srv_[0] : default_3d_srv_index_));
                cmd_list_->SetGraphicsRootDescriptorTable(15, srvGpuHandle(active_rt_refl_ao_srv));
                cmd_list_->SetGraphicsRootDescriptorTable(16, srvGpuHandle(albedo_metal_srv_index_));
                cmd_list_->SetGraphicsRootShaderResourceView(17, rt_tlas_ ? rt_tlas_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetGraphicsRootShaderResourceView(18, rt_inst_meta_buf_ ? rt_inst_meta_buf_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetGraphicsRootDescriptorTable(19, srvGpuHandle(ibl_srv_index_));
                cmd_list_->SetGraphicsRootShaderResourceView(20, rt_inst_geom_buf_ ? rt_inst_geom_buf_->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetGraphicsRootConstantBufferView(21, sdf_gi_cb_s ? sdf_gi_cb_s->GetGPUVirtualAddress() : frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetGraphicsRootDescriptorTable(22, srvGpuHandle(active_sdf_srv));
            };
            bindPostRootShared();

            // Pass 2d: Half-Res GTAO + Bilateral Blur
            const bool run_gtao = ((aaa_flags & 1u) != 0u);
            if (run_gtao) {
                const int ts_gtao = tsBegin("GTAO_Bilateral");
                const int gw = std::max(1, width_ / 2), gh = std::max(1, height_ / 2);
                D3D12_VIEWPORT gvp{0.f, 0.f, static_cast<float>(gw), static_cast<float>(gh), 0.f, 1.f};
                D3D12_RECT gsc{0, 0, gw, gh};
                cmd_list_->RSSetViewports(1, &gvp);
                cmd_list_->RSSetScissorRects(1, &gsc);
                auto grToRt = MakeTransition(gtao_raw_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                cmd_list_->ResourceBarrier(1, &grToRt);
                cmd_list_->OMSetRenderTargets(1, &gtao_raw_rtv, FALSE, nullptr);
                cmd_list_->SetPipelineState(gtao_pso_.Get());
                cmd_list_->DrawInstanced(3, 1, 0, 0);
                D3D12_RESOURCE_BARRIER gbBar[2] = {
                    MakeTransition(gtao_raw_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    MakeTransition(gtao_blur_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                };
                cmd_list_->ResourceBarrier(2, gbBar);
                cmd_list_->OMSetRenderTargets(1, &gtao_blur_rtv, FALSE, nullptr);
                cmd_list_->SetPipelineState(gtao_blur_pso_.Get());
                cmd_list_->SetGraphicsRootDescriptorTable(4, srvGpuHandle(gtao_raw_srv_index_));
                cmd_list_->DrawInstanced(3, 1, 0, 0);
                auto gbToSr = MakeTransition(gtao_blur_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &gbToSr);
                cmd_list_->RSSetViewports(1, &vp);
                cmd_list_->RSSetScissorRects(1, &scissor);
                tsEnd(ts_gtao);
            }

            // Pass 2e: Full-Res VioGI + Contact Micro-Shadows + 3D Froxel Composite
            {
                constexpr D3D12_RESOURCE_STATES kHdrPostSrvState =
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                const int ts_gi = tsBegin("VioGI_SSR_Composite");
                auto hpToRt = MakeTransition(hdr_post_.Get(), kHdrPostSrvState, D3D12_RESOURCE_STATE_RENDER_TARGET);
                cmd_list_->ResourceBarrier(1, &hpToRt);
                cmd_list_->OMSetRenderTargets(1, &hdr_post_rtv, FALSE, nullptr);
                cmd_list_->SetPipelineState(viogi_pso_.Get());
                cmd_list_->SetGraphicsRootDescriptorTable(1, srvGpuHandle(hdr_srv_index_));
                cmd_list_->SetGraphicsRootDescriptorTable(4, srvGpuHandle(run_gtao ? gtao_blur_srv_index_ : white_srv_index_));
                cmd_list_->DrawInstanced(3, 1, 0, 0);
                // Pass 2e2: 3D Volumetric Clouds (depth-masked sky only, smooth 3D fBM)
                if (((aaa_flags & 256u) != 0u) && cloud_uniforms_.altitude_coverage[3] > 0.5f && clouds_cb_s) {
                    EnsureCloudsPipeline();
                }
                if (((aaa_flags & 256u) != 0u) && cloud_uniforms_.altitude_coverage[3] > 0.5f && clouds_3d_pso_ && clouds_cb_s) {
                    const int ts_cl3 = tsBegin("VolumetricClouds3D");
                    void* cp = nullptr;
                    if (SUCCEEDED(clouds_cb_s->Map(0, nullptr, &cp)) && cp) { std::memcpy(cp, &cloud_uniforms_, sizeof(cloud_uniforms_)); clouds_cb_s->Unmap(0, nullptr); }
                    cmd_list_->SetPipelineState(clouds_3d_pso_.Get());
                    cmd_list_->DrawInstanced(3, 1, 0, 0);
                    tsEnd(ts_cl3);
                }
                // Pass 2e3: 3D Volumetric Fluid Composite
                if (has_fluid_ && fluid_uniforms_.bounds_min[3] > 0.5f && fluid_vol_cb_s && fluid_dens_tex_) {
                    EnsureFluid3DPipelines();
                }
                if (has_fluid_ && fluid_uniforms_.bounds_min[3] > 0.5f && fluid_comp_pso_ && fluid_vol_cb_s && fluid_dens_tex_) {
                    const int ts_fl = tsBegin("Fluid3D_Composite");
                    void* fp = nullptr;
                    if (SUCCEEDED(fluid_vol_cb_s->Map(0, nullptr, &fp)) && fp) { std::memcpy(fp, &fluid_uniforms_, sizeof(fluid_uniforms_)); fluid_vol_cb_s->Unmap(0, nullptr); }
                    cmd_list_->SetPipelineState(fluid_comp_pso_.Get());
                    cmd_list_->DrawInstanced(3, 1, 0, 0);
                    tsEnd(ts_fl);
                }
                auto hpToSr = MakeTransition(hdr_post_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kHdrPostSrvState);
                cmd_list_->ResourceBarrier(1, &hpToSr);
                tsEnd(ts_gi);
            }

            // Pass 2f: Real GPU 64-Bin Auto-Exposure Histogram & Adaptation
            const bool run_ae = ((aaa_flags & 32u) != 0u) && auto_exp_rs_ && ae_hist_pso_ && ae_adapt_pso_ && ae_hist_buf_ && ae_state_buf_;
            if (run_ae) {
                const int ts_ae = tsBegin("AutoExposure");
                auto stToUav = MakeTransition(ae_state_buf_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &stToUav);
                cmd_list_->SetComputeRootSignature(auto_exp_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_s->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(1, srvGpuHandle(hdr_post_srv_index_));
                cmd_list_->SetComputeRootDescriptorTable(2, srvGpuHandle(normal_rough_srv_index_));
                cmd_list_->SetComputeRootUnorderedAccessView(3, ae_hist_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(4, ae_state_buf_->GetGPUVirtualAddress());
                cmd_list_->SetPipelineState(ae_hist_pso_.Get());
                const UINT hw = std::max(1u, (static_cast<UINT>(width_) + 1u) / 2u);
                const UINT hh = std::max(1u, (static_cast<UINT>(height_) + 1u) / 2u);
                cmd_list_->Dispatch((hw + 15u) / 16u, (hh + 15u) / 16u, 1u);
                auto hb = MakeUavBarrier(ae_hist_buf_.Get());
                cmd_list_->ResourceBarrier(1, &hb);
                cmd_list_->SetPipelineState(ae_adapt_pso_.Get());
                cmd_list_->Dispatch(1u, 1u, 1u);
                auto stToPsr = MakeTransition(ae_state_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &stToPsr);
                tsEnd(ts_ae);
            }

            // Re-bind post root sig for Bloom + TAA
            bindPostRootShared();
            cmd_list_->SetGraphicsRootDescriptorTable(1, srvGpuHandle(hdr_post_srv_index_));

            // Pass 2g: 5-Pass 3-Mip Circular Dual-Kawase HDR Bloom Pyramid (zero + halo artifacts!)
            const bool run_bloom = ((aaa_flags & 4u) != 0u) && bloom_m0_ && bloom_m1_ && bloom_m2_ && bloom_down_pso_ && bloom_up_pso_ && post_ext_cb_s;
            if (run_bloom) {
                const int ts_bl = tsBegin("DualKawaseBloom");
                const int bw0 = std::max(1, width_ / 4),  bh0 = std::max(1, height_ / 4);
                const int bw1 = std::max(1, width_ / 8),  bh1 = std::max(1, height_ / 8);
                const int bw2 = std::max(1, width_ / 16), bh2 = std::max(1, height_ / 16);
                auto setVp = [&](int vw, int vh) {
                    D3D12_VIEWPORT bvp{0.f, 0.f, static_cast<float>(vw), static_cast<float>(vh), 0.f, 1.f};
                    D3D12_RECT bsc{0, 0, vw, vh};
                    cmd_list_->RSSetViewports(1, &bvp);
                    cmd_list_->RSSetScissorRects(1, &bsc);
                };
                auto m0_rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart(); m0_rtv.ptr += static_cast<SIZE_T>(8u) * rtv_step_;
                auto m1_rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart(); m1_rtv.ptr += static_cast<SIZE_T>(9u) * rtv_step_;
                auto m2_rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart(); m2_rtv.ptr += static_cast<SIZE_T>(12u) * rtv_step_;
                // 1. Threshold -> m0 (w/4)
                setVp(bw0, bh0);
                auto b0Rt = MakeTransition(bloom_m0_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                cmd_list_->ResourceBarrier(1, &b0Rt);
                cmd_list_->OMSetRenderTargets(1, &m0_rtv, FALSE, nullptr);
                cmd_list_->SetPipelineState(bloom_thresh_pso_.Get());
                cmd_list_->DrawInstanced(3, 1, 0, 0);
                // 2. Down m0 -> m1 (w/8)
                D3D12_RESOURCE_BARRIER d1[2] = {
                    MakeTransition(bloom_m0_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    MakeTransition(bloom_m1_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                };
                cmd_list_->ResourceBarrier(2, d1);
                setVp(bw1, bh1);
                cmd_list_->OMSetRenderTargets(1, &m1_rtv, FALSE, nullptr);
                cmd_list_->SetPipelineState(bloom_down_pso_.Get());
                cmd_list_->SetGraphicsRootConstantBufferView(10, post_ext_cb_s->GetGPUVirtualAddress() + 1u * 256u);
                cmd_list_->SetGraphicsRootDescriptorTable(6, srvGpuHandle(bloom_m0_srv_index_));
                cmd_list_->DrawInstanced(3, 1, 0, 0);
                // 3. Down m1 -> m2 (w/16)
                D3D12_RESOURCE_BARRIER d2[2] = {
                    MakeTransition(bloom_m1_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    MakeTransition(bloom_m2_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                };
                cmd_list_->ResourceBarrier(2, d2);
                setVp(bw2, bh2);
                cmd_list_->OMSetRenderTargets(1, &m2_rtv, FALSE, nullptr);
                cmd_list_->SetGraphicsRootConstantBufferView(10, post_ext_cb_s->GetGPUVirtualAddress() + 2u * 256u);
                cmd_list_->SetGraphicsRootDescriptorTable(6, srvGpuHandle(bloom_m1_srv_index_));
                cmd_list_->DrawInstanced(3, 1, 0, 0);
                // 4. Up m2 -> m1 (additive tent)
                D3D12_RESOURCE_BARRIER u1[2] = {
                    MakeTransition(bloom_m2_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    MakeTransition(bloom_m1_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                };
                cmd_list_->ResourceBarrier(2, u1);
                setVp(bw1, bh1);
                cmd_list_->OMSetRenderTargets(1, &m1_rtv, FALSE, nullptr);
                cmd_list_->SetPipelineState(bloom_up_pso_.Get());
                cmd_list_->SetGraphicsRootConstantBufferView(10, post_ext_cb_s->GetGPUVirtualAddress() + 3u * 256u);
                cmd_list_->SetGraphicsRootDescriptorTable(6, srvGpuHandle(bloom_m2_srv_index_));
                cmd_list_->DrawInstanced(3, 1, 0, 0);
                // 5. Up m1 -> m0 (additive tent)
                D3D12_RESOURCE_BARRIER u2[2] = {
                    MakeTransition(bloom_m1_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    MakeTransition(bloom_m0_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                };
                cmd_list_->ResourceBarrier(2, u2);
                setVp(bw0, bh0);
                cmd_list_->OMSetRenderTargets(1, &m0_rtv, FALSE, nullptr);
                cmd_list_->SetGraphicsRootConstantBufferView(10, post_ext_cb_s->GetGPUVirtualAddress() + 4u * 256u);
                cmd_list_->SetGraphicsRootDescriptorTable(6, srvGpuHandle(bloom_m1_srv_index_));
                cmd_list_->DrawInstanced(3, 1, 0, 0);
                auto b0Sr = MakeTransition(bloom_m0_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &b0Sr);
                cmd_list_->RSSetViewports(1, &vp);
                cmd_list_->RSSetScissorRects(1, &scissor);
                tsEnd(ts_bl);
            }

            // Pass 2h: VioTAA + UE5 AP1 ACES Filmic Tonemap
            {
                const int ts_taa = tsBegin("VioTAA_ACES_Tonemap");
                const uint32_t prev_h = taa_hist_idx_;
                const uint32_t cur_h = 1u - taa_hist_idx_;
                ID3D12Resource* cur_hist_tex = taa_hist_[cur_h].Get();
                D3D12_CPU_DESCRIPTOR_HANDLE cur_hist_rtv = (cur_h == 0u) ? taa0_rtv : taa1_rtv;
                auto chToRt = MakeTransition(cur_hist_tex, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                cmd_list_->ResourceBarrier(1, &chToRt);
                D3D12_CPU_DESCRIPTOR_HANDLE taa_rtvs[2] = {rtv_handle, cur_hist_rtv};
                cmd_list_->OMSetRenderTargets(2, taa_rtvs, FALSE, nullptr);
                cmd_list_->SetPipelineState(taa_tonemap_pso_.Get());
                cmd_list_->SetGraphicsRootDescriptorTable(5, srvGpuHandle(taa_history_valid_ ? taa_hist_srv_index_[prev_h] : hdr_post_srv_index_));
                cmd_list_->SetGraphicsRootDescriptorTable(6, srvGpuHandle(run_bloom ? bloom_m0_srv_index_ : white_srv_index_));
                cmd_list_->DrawInstanced(3, 1, 0, 0);
                auto chToSr = MakeTransition(cur_hist_tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &chToSr);
                taa_hist_idx_ = cur_h;
                taa_history_valid_ = true;
                tsEnd(ts_taa);
            }

            // Restore gfx root sig & bind shared descriptors for decals/HUD/AuxMRT
            bindGfxRootStatic();

            // Deferred decals (depth is already in NPSR|PSR!)
            if (!decals.empty()) EnsureDecalPipeline();
            if (decal_pso_ && !decals.empty()) {
                const int ts_dec = tsBegin("DeferredDecals");
                const UINT decal_stride = 256u;
                auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
                auto drd = MakeBufferDesc(static_cast<UINT64>(decals.size()) * decal_stride);
                ComPtr<ID3D12Resource> decal_cb_ring;
                if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &drd,
                                                               D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&decal_cb_ring)))) {
                    uint8_t* dp = nullptr;
                    if (SUCCEEDED(decal_cb_ring->Map(0, nullptr, reinterpret_cast<void**>(&dp))) && dp) {
                        for (size_t di = 0; di < decals.size(); ++di) {
                            GpuDecalUniforms du = decals[di].uniforms;
                            if (decals[di].texture_id.IsValid()) {
                                auto tit = texture_cache_.find(decals[di].texture_id);
                                if (tit != texture_cache_.end() && tit->second.is_hw_srgb && du.params[2] > 0.5f) {
                                    du.params[2] = 2.0f;
                                }
                            }
                            std::memcpy(dp + di * decal_stride, &du, sizeof(GpuDecalUniforms));
                        }
                        decal_cb_ring->Unmap(0, nullptr);
                    }
                    cmd_list_->OMSetRenderTargets(1, &rtv_handle, FALSE, nullptr);
                    cmd_list_->SetPipelineState(decal_pso_.Get());
                    cmd_list_->SetGraphicsRootDescriptorTable(14, srvGpuHandle(offscreen_depth_srv_index_));
                    for (size_t di = 0; di < decals.size(); ++di) {
                        cmd_list_->SetGraphicsRootConstantBufferView(23, decal_cb_ring->GetGPUVirtualAddress() + di * decal_stride);
                        UINT dsrv = white_srv_index_;
                        if (decals[di].texture_id.IsValid()) {
                            auto tit = texture_cache_.find(decals[di].texture_id);
                            if (tit != texture_cache_.end()) dsrv = tit->second.srv_index;
                        }
                        cmd_list_->SetGraphicsRootDescriptorTable(3, srvGpuHandle(dsrv));
                        cmd_list_->DrawInstanced(3, 1, 0, 0);
                    }
                    cmd_list_->SetGraphicsRootDescriptorTable(14, srvGpuHandle(default_depth_srv_index_));
                    transient_bufs.push_back(std::move(decal_cb_ring));
                }
                tsEnd(ts_dec);
            }
            auto depthToWrite = MakeTransition(offscreen_depth_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            cmd_list_->ResourceBarrier(1, &depthToWrite);
            cmd_list_->OMSetRenderTargets(1, &rtv_handle, FALSE, &dsv_handle);
        } else {
            taa_history_valid_ = false;
            // Pass 2b: Deferred Decal projection (reads offscreen_depth_ SRV with DSV unbound)
            if (!decals.empty()) EnsureDecalPipeline();
            if (decal_pso_ && !decals.empty()) {
                const int ts_dec = tsBegin("DeferredDecals");
                const UINT decal_stride = 256u;
                auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
                auto drd = MakeBufferDesc(static_cast<UINT64>(decals.size()) * decal_stride);
                ComPtr<ID3D12Resource> decal_cb_ring;
                if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &drd,
                                                               D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&decal_cb_ring)))) {
                    uint8_t* dp = nullptr;
                    if (SUCCEEDED(decal_cb_ring->Map(0, nullptr, reinterpret_cast<void**>(&dp))) && dp) {
                        for (size_t di = 0; di < decals.size(); ++di) {
                            GpuDecalUniforms du = decals[di].uniforms;
                            if (decals[di].texture_id.IsValid()) {
                                auto tit = texture_cache_.find(decals[di].texture_id);
                                if (tit != texture_cache_.end() && tit->second.is_hw_srgb && du.params[2] > 0.5f) {
                                    du.params[2] = 2.0f;
                                }
                            }
                            std::memcpy(dp + di * decal_stride, &du, sizeof(GpuDecalUniforms));
                        }
                        decal_cb_ring->Unmap(0, nullptr);
                    }
                    auto depthToSrv = MakeTransition(offscreen_depth_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    cmd_list_->ResourceBarrier(1, &depthToSrv);
                    cmd_list_->OMSetRenderTargets(1, &rtv_handle, FALSE, nullptr);
                    cmd_list_->SetPipelineState(decal_pso_.Get());
                    cmd_list_->SetGraphicsRootDescriptorTable(14, srvGpuHandle(offscreen_depth_srv_index_));
                    for (size_t di = 0; di < decals.size(); ++di) {
                        cmd_list_->SetGraphicsRootConstantBufferView(23, decal_cb_ring->GetGPUVirtualAddress() + di * decal_stride);
                        UINT dsrv = white_srv_index_;
                        if (decals[di].texture_id.IsValid()) {
                            auto tit = texture_cache_.find(decals[di].texture_id);
                            if (tit != texture_cache_.end()) dsrv = tit->second.srv_index;
                        }
                        cmd_list_->SetGraphicsRootDescriptorTable(3, srvGpuHandle(dsrv));
                        cmd_list_->DrawInstanced(3, 1, 0, 0);
                    }
                    auto depthToWrite = MakeTransition(offscreen_depth_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                    cmd_list_->ResourceBarrier(1, &depthToWrite);
                    cmd_list_->OMSetRenderTargets(1, &rtv_handle, FALSE, &dsv_handle);
                    cmd_list_->SetGraphicsRootDescriptorTable(14, srvGpuHandle(default_depth_srv_index_));
                    transient_bufs.push_back(std::move(decal_cb_ring));
                }
                tsEnd(ts_dec);
            }
            drawSubset(true);
            tsEnd(ts_geom);
        }
        last_indirect_stats_.direct_submitted = submitted_draws;
        last_indirect_stats_.indirect_submitted = static_cast<uint32_t>(draws.size());
        last_indirect_stats_.indirect_visible = submitted_draws;
        last_indirect_stats_.indirect_culled = culled_draws;
        last_indirect_stats_.indirect_buckets = used_psos_cnt;
        last_indirect_stats_.persistent_scene_slots = static_cast<uint32_t>(std::max(draws.size(), mesh_cache_.size()));
        last_indirect_stats_.two_phase_retested = retested_draws;
        last_indirect_stats_.two_phase_rescued = rescued_draws;
        last_indirect_stats_.meshlet_draws_submitted = meshlet_draws;
        last_indirect_stats_.meshlet_custom_pso_draws = meshlet_custom;
        last_indirect_stats_.meshlet_groups_tested = meshlet_groups;
        last_indirect_stats_.meshlet_indirect_dispatches = (meshlet_draws > 0u) ? 1u : 0u;

        // Issue #131: Record continuous visibility for drawn skinned instances
        for (size_t i = 0; i < draws.size(); ++i) {
            if (!draw_visible[i]) continue;
            auto it = mesh_cache_.find(draws[i].mesh_id);
            if (it != mesh_cache_.end() && it->second.is_skinned_inst) {
                it->second.last_drawn_frame = frame_seq;
            }
        }

        // Record G-buffer auxiliary targets (normals/velocity/semantic pick) cleanly into GPU MRTs
        const bool aux_mrt_ran = (run_aux_mrt && pick_cb_ring_s != nullptr);
        if (aux_mrt_ran) {
            if (use_hdr_post) {
                auto nrToRt = MakeTransition(normal_rough_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                cmd_list_->ResourceBarrier(1, &nrToRt);
            }
            D3D12_CPU_DESCRIPTOR_HANDLE aux_rtvs[3] = {nr_rtv, vel_rtv, pick_rtv};
            cmd_list_->ClearDepthStencilView(dsv_handle, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
            cmd_list_->OMSetRenderTargets(3, aux_rtvs, FALSE, &dsv_handle);
            for (size_t i = 0; i < draws.size(); ++i) {
                const auto& d = draws[i];
                if (d.translucent || !draw_visible[i]) continue;
                auto it = mesh_cache_.find(d.mesh_id);
                if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) continue;
                const bool use_skin_vel = d.has_skinned_prev_pos && it->second.has_prev_pos &&
                                          it->second.last_skinned_frame == frame_seq &&
                                          it->second.prev_vb != nullptr && aux_mrt_skin_pso_ != nullptr;
                cmd_list_->SetPipelineState(use_skin_vel ? aux_mrt_skin_pso_.Get() : aux_mrt_pso_.Get());
                D3D12_VERTEX_BUFFER_VIEW vbvs[2] = {
                    {it->second.vb->GetGPUVirtualAddress(),
                     static_cast<UINT>(sizeof(GpuVertex) * it->second.vertex_count),
                     static_cast<UINT>(sizeof(GpuVertex))},
                    {use_skin_vel ? it->second.prev_vb->GetGPUVirtualAddress() : it->second.vb->GetGPUVirtualAddress(),
                     static_cast<UINT>(sizeof(GpuVertex) * it->second.vertex_count),
                     static_cast<UINT>(sizeof(GpuVertex))},
                };
                D3D12_INDEX_BUFFER_VIEW ibv{it->second.ib->GetGPUVirtualAddress(),
                                            static_cast<UINT>(it->second.index_stride * it->second.index_count),
                                            it->second.index_format};
                cmd_list_->IASetVertexBuffers(0, use_skin_vel ? 2u : 1u, vbvs);
                cmd_list_->IASetIndexBuffer(&ibv);
                cmd_list_->SetGraphicsRootConstantBufferView(1, draw_cb_ring_s->GetGPUVirtualAddress() + i * draw_stride);
                cmd_list_->SetGraphicsRootConstantBufferView(10, pick_cb_ring_s->GetGPUVirtualAddress() + i * pick_stride);
                uint32_t icount = (d.index_count > 0 && d.first_index + d.index_count <= it->second.index_count)
                    ? d.index_count : it->second.index_count;
                uint32_t fidx = (d.first_index + icount <= it->second.index_count) ? d.first_index : 0u;
                cmd_list_->DrawIndexedInstanced(icount, 1, fidx, 0, 0);
            }
            cmd_list_->OMSetRenderTargets(1, &rtv_handle, FALSE, &dsv_handle);
        }

        // Pass 3: Persistent Wave 7/8 Uber-Material VioVisBuf (GPU Task/Cull -> Clear -> ExecuteIndirect SW Raster [SM6.6/SM6.5] -> Classify -> Shade [SM6.6/SM6.5])
        if (run_visbuf && vb_cand_meshlets > 0u && vb_cb_buf_[slot] && vb_draws_buf_[slot] && use_visbuf_indirect) {
            const int ts_vb = tsBegin("VioVisBuf_SW_Classify_Shade");
            auto hToUav = MakeTransition(hdr_color_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cmd_list_->ResourceBarrier(1, &hToUav);

            // Reset GPU stats & indirect args from persistent zero/init upload buffers (zero transient allocs!)
            D3D12_RESOURCE_BARRIER reset_pre[2] = {
                MakeTransition(visbuf_stats_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                MakeTransition(vb_indirect_args_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)
            };
            cmd_list_->ResourceBarrier(2, reset_pre);
            cmd_list_->CopyBufferRegion(visbuf_stats_buf_.Get(), 0, vb_zero_stats_buf_.Get(), 0, 32u);
            cmd_list_->CopyBufferRegion(vb_indirect_args_buf_.Get(), 0, vb_init_indirect_buf_.Get(), 0, 16u);
            D3D12_RESOURCE_BARRIER reset_post[2] = {
                MakeTransition(visbuf_stats_buf_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                MakeTransition(vb_indirect_args_buf_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
            };
            cmd_list_->ResourceBarrier(2, reset_post);

            // Clear visibility & depth buffers
            cmd_list_->SetComputeRootSignature(visbuf_clear_rs_.Get());
            cmd_list_->SetPipelineState(visbuf_clear_pso_.Get());
            cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf_[slot]->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(1, visbuf_sw_depth_->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(2, visbuf_sw_vis_->GetGPUVirtualAddress());
            cmd_list_->Dispatch((static_cast<UINT>(width_) + 15u) / 16u, (static_cast<UINT>(height_) + 15u) / 16u, 1);

            // GPU Meshlet Task Generation, Cluster LOD Error Selection & Frustum Culling
            cmd_list_->SetComputeRootSignature(visbuf_build_tasks_rs_.Get());
            cmd_list_->SetPipelineState(visbuf_build_tasks_pso_.Get());
            cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf_[slot]->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(1, vb_draws_buf_[slot]->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(2, vb_pool_meshlets_->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(3, vb_tasks_buf_->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(4, vb_indirect_args_buf_->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(5, visbuf_stats_buf_->GetGPUVirtualAddress());
            cmd_list_->Dispatch((vb_cand_meshlets + 63u) / 64u, 1, 1);

            D3D12_RESOURCE_BARRIER pre_raster[4] = {
                MakeUavBarrier(visbuf_sw_depth_.Get()),
                MakeUavBarrier(visbuf_sw_vis_.Get()),
                MakeTransition(vb_tasks_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                MakeTransition(vb_indirect_args_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)
            };
            cmd_list_->ResourceBarrier(4, pre_raster);

            // SW Micro-Triangle Rasterizer via ExecuteIndirect (SM 6.6 ResourceDescriptorHeap or SM 6.5 fallback)
            if (use_visbuf_sm66) {
                cmd_list_->SetComputeRootSignature(visbuf_raster_sm66_rs_.Get());
                cmd_list_->SetPipelineState(visbuf_sw_raster_sm66_pso_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf_[slot]->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(1, visbuf_sw_depth_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(2, visbuf_sw_vis_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(3, visbuf_stats_buf_->GetGPUVirtualAddress());
            } else {
                cmd_list_->SetComputeRootSignature(visbuf_raster_rs_.Get());
                cmd_list_->SetPipelineState(visbuf_sw_raster_pso_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf_[slot]->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(1, vb_draws_buf_[slot]->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(2, vb_tasks_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(3, vb_pool_meshlets_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(4, vb_pool_mverts_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(5, vb_pool_mtris_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(6, vb_pool_verts_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(7, visbuf_sw_depth_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(8, visbuf_sw_vis_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(9, visbuf_stats_buf_->GetGPUVirtualAddress());
            }
            cmd_list_->ExecuteIndirect(visbuf_dispatch_cmd_sig_.Get(), 1u, vb_indirect_args_buf_.Get(), 0u, nullptr, 0u);

            D3D12_RESOURCE_BARRIER ubs2[3] = {MakeUavBarrier(visbuf_sw_depth_.Get()), MakeUavBarrier(visbuf_sw_vis_.Get()), MakeUavBarrier(visbuf_stats_buf_.Get())};
            cmd_list_->ResourceBarrier(3, ubs2);

            // 16x16 Tile Classification
            if (visbuf_tile_classify_) {
                cmd_list_->SetComputeRootSignature(visbuf_classify_rs_.Get());
                cmd_list_->SetPipelineState(visbuf_classify_pso_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf_[slot]->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(1, vb_draws_buf_[slot]->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(2, visbuf_sw_vis_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(3, visbuf_tiles_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(4, visbuf_stats_buf_->GetGPUVirtualAddress());
                cmd_list_->Dispatch((static_cast<UINT>(width_) + 15u) / 16u, (static_cast<UINT>(height_) + 15u) / 16u, 1);
                D3D12_RESOURCE_BARRIER ub3 = MakeUavBarrier(visbuf_stats_buf_.Get());
                cmd_list_->ResourceBarrier(1, &ub3);
            }

            // Deferred Uber Shade (SM 6.6 ResourceDescriptorHeap 1024+ bindless or SM 6.5 fallback)
            if (use_visbuf_sm66) {
                cmd_list_->SetComputeRootSignature(visbuf_shade_sm66_rs_.Get());
                cmd_list_->SetPipelineState(visbuf_shade_sm66_pso_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf_[slot]->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(1, visbuf_sw_vis_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(2, visbuf_stats_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(3, srvGpuHandle(hdr_uav_index_));
                cmd_list_->SetComputeRootUnorderedAccessView(4, visbuf_tiles_->GetGPUVirtualAddress());
            } else {
                cmd_list_->SetComputeRootSignature(visbuf_shade_rs_.Get());
                cmd_list_->SetPipelineState(visbuf_shade_pso_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf_[slot]->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(1, vb_draws_buf_[slot]->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(2, vb_pool_meshlets_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(3, vb_pool_mverts_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(4, vb_pool_mtris_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(5, vb_pool_verts_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(6, visbuf_sw_vis_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(7, visbuf_stats_buf_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootDescriptorTable(8, srvGpuHandle(hdr_uav_index_));
                cmd_list_->SetComputeRootUnorderedAccessView(9, visbuf_tiles_->GetGPUVirtualAddress());
            }
            cmd_list_->Dispatch((static_cast<UINT>(width_) + 15u) / 16u, (static_cast<UINT>(height_) + 15u) / 16u, 1);

            // Double-buffered async readback of stats (32B) + indirect counts (16B)
            const uint32_t rb_slot = visbuf_stats_ring_idx_ & 1u;
            D3D12_RESOURCE_BARRIER copy_pre[2] = {
                MakeTransition(visbuf_stats_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                MakeTransition(vb_indirect_args_buf_.Get(), D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE)
            };
            cmd_list_->ResourceBarrier(2, copy_pre);
            if (visbuf_stats_rb_[rb_slot]) {
                cmd_list_->CopyBufferRegion(visbuf_stats_rb_[rb_slot].Get(), 0u, visbuf_stats_buf_.Get(), 0u, 32u);
                cmd_list_->CopyBufferRegion(visbuf_stats_rb_[rb_slot].Get(), 32u, vb_indirect_args_buf_.Get(), 0u, 16u);
            }
            D3D12_RESOURCE_BARRIER copy_post[4] = {
                MakeTransition(visbuf_stats_buf_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                MakeTransition(vb_indirect_args_buf_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                MakeTransition(vb_tasks_buf_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                MakeTransition(hdr_color_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)
            };
            cmd_list_->ResourceBarrier(4, copy_post);
            tsEnd(ts_vb);
        }

        // Pass 4: 2D HUD / SDF Typography Overlay
        if (hud_vb && !hud_verts.empty()) {
            cmd_list_->SetGraphicsRootSignature(gfx_root_sig_.Get());
            cmd_list_->OMSetRenderTargets(1, &rtv_handle, FALSE, &dsv_handle);
            cmd_list_->SetPipelineState(hud_pso_.Get());
            D3D12_VERTEX_BUFFER_VIEW vbv{hud_vb->GetGPUVirtualAddress(),
                                         static_cast<UINT>(sizeof(HudVertexGpu) * hud_verts.size()),
                                         static_cast<UINT>(sizeof(HudVertexGpu))};
            cmd_list_->IASetVertexBuffers(0, 1, &vbv);
            cmd_list_->SetGraphicsRootDescriptorTable(3, srvGpuHandle(font_srv_index_));
            UINT cur_hud_srv = UINT_MAX;
            for (size_t qi = 0; qi < hud_quads.size(); ++qi) {
                const auto& q = hud_quads[qi];
                UINT want_srv = white_srv_index_;
                if (q.is_text == 3u && q.texture_id.IsValid()) {
                    auto tit = texture_cache_.find(q.texture_id);
                    if (tit != texture_cache_.end()) want_srv = tit->second.srv_index;
                }
                if (want_srv != cur_hud_srv) {
                    cmd_list_->SetGraphicsRootDescriptorTable(11, srvGpuHandle(want_srv));
                    cur_hud_srv = want_srv;
                }
                cmd_list_->DrawInstanced(6u, 1u, static_cast<UINT>(qi * 6u), 0u);
            }
        }

        D3D12_RESOURCE_BARRIER post_barriers[4]{};
        UINT post_b_cnt = 0u;
        post_barriers[post_b_cnt++] = MakeTransition(offscreen_color_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
        if (has_aux_targets) {
            post_barriers[post_b_cnt++] = MakeTransition(velocity_rt_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            post_barriers[post_b_cnt++] = MakeTransition(actor_pick_rt_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
        }
        const bool nr_needs_transition = !use_hdr_post || aux_mrt_ran;
        if (nr_needs_transition) {
            post_barriers[post_b_cnt++] = MakeTransition(normal_rough_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        }
        cmd_list_->ResourceBarrier(post_b_cnt, post_barriers);

        if (swapchain_) {
            ComPtr<ID3D12Resource> backbuf;
            if (SUCCEEDED(swapchain_->GetBuffer(swapchain_->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&backbuf)))) {
                auto bbToDest = MakeTransition(backbuf.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd_list_->ResourceBarrier(1, &bbToDest);
                cmd_list_->CopyResource(backbuf.Get(), offscreen_color_.Get());
                auto bbToPres = MakeTransition(backbuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
                cmd_list_->ResourceBarrier(1, &bbToPres);
            }
        }

        if (dx12_direct_clustered_ran && cluster_grid_buf_ && cluster_indices_buf_) {
            // Return explicitly-transitioned clustered buffers to COMMON so async compute queue sees COMMON on subsequent frames
            D3D12_RESOURCE_BARRIER cToCommon[2] = {
                MakeTransition(cluster_grid_buf_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON),
                MakeTransition(cluster_indices_buf_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON),
            };
            cmd_list_->ResourceBarrier(2, cToCommon);
        }

        if (ts_query_heap_ && ts_readback_buf_) {
            cmd_list_->EndQuery(ts_query_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts_base + 1u);
            cmd_list_->ResolveQueryData(ts_query_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts_base, next_ts_slot,
                                        ts_readback_buf_.Get(), static_cast<UINT64>(ts_base) * sizeof(uint64_t));
        }

        // Issue #155: In-command-list CopyTextureRegion into bounded D3D12_HEAP_TYPE_READBACK staging ring
        // (offscreen_color_ is already in D3D12_RESOURCE_STATE_COPY_SOURCE after post_barriers above).
        int armed_slot_encoded = -1;
        if (armed_capture_slot_idx_ >= 0 &&
            armed_capture_slot_idx_ < static_cast<int>(async_capture_slots_.size())) {
            const int cap_idx = armed_capture_slot_idx_;
            armed_capture_slot_idx_ = -1;
            auto& cap_slot = async_capture_slots_[static_cast<size_t>(cap_idx)];
            if (offscreen_color_ && device_) {
                auto desc = offscreen_color_->GetDesc();
                D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
                UINT num_rows = 0u;
                UINT64 row_bytes = 0u, total_bytes = 0u;
                device_->GetCopyableFootprints(&desc, 0u, 1u, 0u, &fp, &num_rows, &row_bytes, &total_bytes);
                if (total_bytes > 0u) {
                    if (!cap_slot.staging_buf || cap_slot.buf_bytes < total_bytes) {
                        if (cap_slot.buf_bytes > 0u && allocated_gpu_bytes_ >= cap_slot.buf_bytes) {
                            allocated_gpu_bytes_ -= cap_slot.buf_bytes;
                        }
                        cap_slot.staging_buf.Reset();
                        cap_slot.buf_bytes = 0u;
                        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
                        auto rb_rd = MakeBufferDesc(total_bytes);
                        if (SUCCEEDED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_rd,
                                                                       D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                                       IID_PPV_ARGS(&cap_slot.staging_buf))) &&
                            cap_slot.staging_buf) {
                            cap_slot.buf_bytes = total_bytes;
                            allocated_gpu_bytes_ += total_bytes;
                        }
                    }
                    if (cap_slot.staging_buf) {
                        D3D12_TEXTURE_COPY_LOCATION src_loc{offscreen_color_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                        D3D12_TEXTURE_COPY_LOCATION dst_loc{cap_slot.staging_buf.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                        dst_loc.PlacedFootprint = fp;
                        cmd_list_->CopyTextureRegion(&dst_loc, 0u, 0u, 0u, &src_loc, nullptr);
                        cap_slot.width = width_;
                        cap_slot.height = height_;
                        cap_slot.copy_bytes = total_bytes;
                        cap_slot.footprint = fp;
                        cap_slot.armed = false;
                        cap_slot.failed = false;
                        armed_slot_encoded = cap_idx;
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
            } else {
                cap_slot.armed = false;
                cap_slot.submitted = false;
                cap_slot.failed = true;
            }
        }

        cmd_list_->Close();
        if (dx12_async_submitted && async_compute_fence_) {
            queue_->Wait(async_compute_fence_.Get(), async_compute_fence_val_);
        }
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        if (swapchain_) swapchain_->Present(0, 0);

        // Issue #157: Signal per-slot fence and RETURN IMMEDIATELY (ZERO per-frame WaitForGpu stall!).
        const UINT64 submitted_fence = ++fence_val_;
        if (queue_ && fence_) {
            queue_->Signal(fence_.Get(), submitted_fence);
        }
        frame_fence_vals_[slot] = submitted_fence;
        active_recording_slot_ = UINT_MAX;
        frame_ts_pending_[slot] = (ts_query_heap_ != nullptr && ts_readback_buf_ != nullptr);
        frame_ts_seq_[slot] = frame_seq;
        submitted_frame_seq_ = frame_seq;
        if (use_hdr_post && vsm_mark_tick && vsm_zero_req_buf_ && vsm_page_req_rb_s) {
            vsm_req_rb_fence_[slot] = submitted_fence;
        }
        if (armed_slot_encoded >= 0) {
            auto& cap_slot = async_capture_slots_[static_cast<size_t>(armed_slot_encoded)];
            cap_slot.fence_val = submitted_fence;
            cap_slot.submitted = true;
        }
        frame_slot_idx_++;

        // Opportunistically harvest any already-completed frame timestamp slot without blocking CPU.
        HarvestCompletedTimestampsNonBlocking();

        // Double-buffered async VisBuf stats readback (zero per-frame Map/Unmap stalls)
        if (run_visbuf && vb_cand_meshlets > 0u && use_visbuf_indirect) {
            const uint32_t cur_slot = visbuf_stats_ring_idx_ & 1u;
            visbuf_stats_fence_[cur_slot] = submitted_fence;
            visbuf_stats_pending_[cur_slot] = true;
            visbuf_stats_ring_idx_++;

            // Harvest the oldest completed slot non-blockingly
            const uint64_t completed = fence_ ? fence_->GetCompletedValue() : submitted_fence;
            int harvest_slot = -1;
            const uint32_t prev_slot = (cur_slot ^ 1u);
            if (visbuf_stats_pending_[prev_slot] && completed >= visbuf_stats_fence_[prev_slot] && visbuf_stats_mapped_[prev_slot]) {
                harvest_slot = static_cast<int>(prev_slot);
            } else if (visbuf_stats_pending_[cur_slot] && completed >= visbuf_stats_fence_[cur_slot] && visbuf_stats_mapped_[cur_slot]) {
                harvest_slot = static_cast<int>(cur_slot);
            }
            if (harvest_slot >= 0) {
                const uint32_t* sp = visbuf_stats_mapped_[harvest_slot];
                last_visbuf_stats_.visbuf_passes++;
                last_visbuf_stats_.sw_tris_rasterized = sp[0];
                last_visbuf_stats_.visbuf_pixels_shaded = sp[1];
                last_visbuf_stats_.tiles_classified = sp[2];
                last_visbuf_stats_.binned_tile_count = sp[2];
                last_visbuf_stats_.material_buckets_active = static_cast<uint32_t>(std::popcount(sp[3]));
                last_visbuf_stats_.empty_tile_count = sp[4];
                last_visbuf_stats_.lod_selected_cluster_count = sp[5];
                last_visbuf_stats_.meshlets_sw = sp[8]; // visible indirect task count
                last_visbuf_stats_.meshlets_hw = sp[8];
                last_visbuf_stats_.tasks_culled = sp[11];
                last_visbuf_stats_.culled_cluster_count = sp[11];
                last_visbuf_stats_.bindless_texture_count = vb_bindless_tex_count;
                last_visbuf_stats_.pool_compactions = vb_pool_compactions_;
                last_visbuf_stats_.sw_depth_resolved = visbuf_depth_resolve_ ? 1u : 0u;
                last_visbuf_stats_.persistent_pool_meshes = static_cast<uint32_t>(vb_mesh_pool_allocs_.size());
                last_visbuf_stats_.transient_allocs_last_frame = vb_transient_allocs;
                last_visbuf_stats_.sm66_bindless_active = use_visbuf_sm66;
                last_visbuf_stats_.gpu_indirect_tasks = true;
                visbuf_stats_pending_[harvest_slot] = false;
            }
        }

        HarvestValidationErrors();
        return true;
    }

    // ---- Wave 7/8 Visibility Buffer Controls ----
    bool SupportsVisibilityBuffer() const override { return initialized_ && device_ != nullptr && !hlsl_source_.empty(); }
    void SetVisibilityBufferEnabled(bool enabled) override {
        visbuf_enabled_ = enabled;
        if (enabled && initialized_) EnsureVisBufPipelines();
    }
    bool IsVisibilityBufferEnabled() const override { return visbuf_enabled_; }
    void SetVisBufTileClassificationEnabled(bool enabled) override { visbuf_tile_classify_ = enabled; }
    bool IsVisBufTileClassificationEnabled() const override { return visbuf_tile_classify_; }
    void SetVisBufDepthResolveEnabled(bool enabled) override { visbuf_depth_resolve_ = enabled; }
    bool IsVisBufDepthResolveEnabled() const override { return visbuf_depth_resolve_; }
    GpuVisBufStats LastVisBufStats() const override { return last_visbuf_stats_; }
    bool SupportsVisBufBindlessSm66() const override { return initialized_ && visbuf_sm66_supported_ && device_ != nullptr && !hlsl_source_.empty(); }
    void SetVisBufBindlessSm66Enabled(bool enabled) override { visbuf_sm66_enabled_ = enabled && SupportsVisBufBindlessSm66(); }
    bool IsVisBufBindlessSm66Enabled() const override { return visbuf_sm66_enabled_ && SupportsVisBufBindlessSm66(); }

    // ---- Persistent FVioGpuScene Upload-Heap Ring-Buffer Streaming (Issue #21) ----
    bool SyncGpuSceneBuffer(FVioGpuSceneBuffer& gpu_scene) override {
        if (!initialized_ || !device_ || !srv_heap_ || !cmd_list_ || !cmd_alloc_ || !queue_) return false;
        const auto& instances = gpu_scene.Instances();
        const uint32_t instance_count = static_cast<uint32_t>(instances.size());

        std::vector<std::pair<uint32_t, uint32_t>> dirty_ranges;
        gpu_scene.CollectDirtyRanges(dirty_ranges);

        bool grew_buffer = false;
        if (instance_count > gpu_scene_capacity_) {
            // Issue #157: Drain in-flight pipelined frames before replacing/updating shared gpu_scene_buf_ & SRV!
            if (gpu_scene_buf_) WaitForGpu();
            uint32_t new_cap = std::max<uint32_t>(gpu_scene_capacity_ > 0u ? gpu_scene_capacity_ * 2u : 1024u, instance_count);
            auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
            auto rd = MakeBufferDesc(static_cast<UINT64>(new_cap) * sizeof(FVioGpuSceneInstance), D3D12_RESOURCE_FLAG_NONE);
            ComPtr<ID3D12Resource> new_buf;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                                        nullptr, IID_PPV_ARGS(&new_buf)))) {
                return false;
            }
            gpu_scene_buf_ = std::move(new_buf);
            gpu_scene_capacity_ = new_cap;
            grew_buffer = true;

            // Allocate SRV slot ONCE and update descriptor in-place (zero descriptor leaks!)
            if (gpu_scene_srv_index_ == UINT_MAX) {
                if (next_srv_index_ >= kSrvHeapCapacity) return false;
                gpu_scene_srv_index_ = next_srv_index_++;
            }
            D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Format = DXGI_FORMAT_UNKNOWN;
            srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            srv.Buffer.FirstElement = 0;
            srv.Buffer.NumElements = gpu_scene_capacity_;
            srv.Buffer.StructureByteStride = sizeof(FVioGpuSceneInstance);
            D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            h.ptr += static_cast<SIZE_T>(gpu_scene_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(gpu_scene_buf_.Get(), &srv, h);
        }

        if (grew_buffer && instance_count > 0u) {
            dirty_ranges.clear();
            dirty_ranges.emplace_back(0u, instance_count);
        }

        last_gpu_scene_stats_.capacity_instances = gpu_scene_capacity_;
        last_gpu_scene_stats_.active_instances = gpu_scene.GetStats().active_instances;
        last_gpu_scene_stats_.srv_descriptor_index = (gpu_scene_srv_index_ == UINT_MAX) ? 0u : gpu_scene_srv_index_;

        if (dirty_ranges.empty() || !gpu_scene_buf_) {
            last_gpu_scene_stats_.last_dirty_ranges = 0u;
            last_gpu_scene_stats_.last_dirty_instances = 0u;
            return true;
        }

        UINT64 total_dirty_bytes = 0u;
        uint32_t total_dirty_instances = 0u;
        for (const auto& [start, count] : dirty_ranges) {
            if (count == 0u || start >= instance_count) continue;
            const uint32_t clamped = std::min(count, instance_count - start);
            total_dirty_instances += clamped;
            total_dirty_bytes += (static_cast<UINT64>(clamped) * sizeof(FVioGpuSceneInstance) + 15u) & ~15u;
        }
        if (total_dirty_bytes == 0u) {
            last_gpu_scene_stats_.last_dirty_ranges = 0u;
            last_gpu_scene_stats_.last_dirty_instances = 0u;
            return true;
        }

        // Ensure persistent upload-heap ring buffer (default 2 MB for #156 VRAM savings, auto-grow if a single batch exceeds it)
        const UINT64 min_ring = std::max<UINT64>(2ULL * 1024ULL * 1024ULL, total_dirty_bytes);
        if (!gpu_scene_upload_ring_ || gpu_scene_ring_size_ < min_ring) {
            if (gpu_scene_upload_ring_) WaitForGpu();
            if (gpu_scene_upload_ring_ && gpu_scene_ring_mapped_) {
                gpu_scene_upload_ring_->Unmap(0, nullptr);
            }
            gpu_scene_upload_ring_.Reset();
            gpu_scene_ring_mapped_ = nullptr;
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto rrd = MakeBufferDesc(min_ring);
            if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rrd,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                        IID_PPV_ARGS(&gpu_scene_upload_ring_)))) {
                return false;
            }
            void* mp = nullptr;
            if (FAILED(gpu_scene_upload_ring_->Map(0, nullptr, &mp)) || !mp) {
                gpu_scene_upload_ring_.Reset();
                return false;
            }
            gpu_scene_ring_mapped_ = static_cast<uint8_t*>(mp);
            gpu_scene_ring_size_ = min_ring;
            gpu_scene_ring_head_ = 0u;
        }

        // Wrap ring head if the entire batch doesn't fit contiguously in the remaining tail
        if (gpu_scene_ring_head_ + total_dirty_bytes > gpu_scene_ring_size_) {
            gpu_scene_ring_head_ = 0u;
            last_gpu_scene_stats_.ring_wraps++;
        }

        // Issue #157: Drain in-flight pipelined frames before mutating shared gpu_scene_buf_ / cmd_alloc_
        WaitForGpu();
        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        auto toDest = MakeTransition(gpu_scene_buf_.Get(),
                                     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                     D3D12_RESOURCE_STATE_COPY_DEST);
        cmd_list_->ResourceBarrier(1, &toDest);

        uint32_t uploaded_ranges = 0u;
        for (const auto& [start, count] : dirty_ranges) {
            if (count == 0u || start >= instance_count) continue;
            const uint32_t clamped = std::min(count, instance_count - start);
            const UINT64 bytes = static_cast<UINT64>(clamped) * sizeof(FVioGpuSceneInstance);
            const UINT64 aligned = (bytes + 15u) & ~15u;
            if (gpu_scene_ring_head_ + aligned > gpu_scene_ring_size_) {
                gpu_scene_ring_head_ = 0u;
                last_gpu_scene_stats_.ring_wraps++;
            }
            std::memcpy(gpu_scene_ring_mapped_ + gpu_scene_ring_head_,
                        instances.data() + start, static_cast<size_t>(bytes));
            cmd_list_->CopyBufferRegion(gpu_scene_buf_.Get(),
                                        static_cast<UINT64>(start) * sizeof(FVioGpuSceneInstance),
                                        gpu_scene_upload_ring_.Get(),
                                        gpu_scene_ring_head_,
                                        bytes);
            gpu_scene_ring_head_ += aligned;
            uploaded_ranges++;
        }

        auto toSr = MakeTransition(gpu_scene_buf_.Get(),
                                   D3D12_RESOURCE_STATE_COPY_DEST,
                                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        cmd_list_->ResourceBarrier(1, &toSr);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        last_gpu_scene_stats_.last_dirty_ranges = uploaded_ranges;
        last_gpu_scene_stats_.last_dirty_instances = total_dirty_instances;
        last_gpu_scene_stats_.total_dirty_uploads += total_dirty_instances;
        last_gpu_scene_stats_.ring_bytes_uploaded += total_dirty_bytes;
        return true;
    }

    GpuSceneRingStats LastGpuSceneRingStats() const override { return last_gpu_scene_stats_; }

    bool ReadbackSkyAtmosphereLuts(GpuSkyAtmosphereLutSnapshot& out_luts) override {
        out_luts = {};
        if (!initialized_ || !device_ || !queue_ || !cmd_alloc_ || !cmd_list_ ||
            !sky_trans_lut_tex_ || !sky_ms_lut_tex_ || !sky_aerial_lut_tex_ ||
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
        constexpr D3D12_RESOURCE_STATES kAtmoSrvState =
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
        auto readTex = [&](ID3D12Resource* res, uint32_t w, uint32_t h, uint32_t d, std::vector<float>& dst) -> bool {
            if (!res) return false;
            D3D12_RESOURCE_DESC rd = res->GetDesc();
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
            UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
            device_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
            auto rb_desc = MakeBufferDesc(total_bytes);
            ComPtr<ID3D12Resource> rb;
            if (FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_desc,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))) {
                return false;
            }
            cmd_alloc_->Reset();
            cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
            auto toSrc = MakeTransition(res, kAtmoSrvState, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cmd_list_->ResourceBarrier(1, &toSrc);
            D3D12_TEXTURE_COPY_LOCATION src_loc{res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            D3D12_TEXTURE_COPY_LOCATION dst_loc{rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            dst_loc.PlacedFootprint = fp;
            cmd_list_->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
            auto toSrv = MakeTransition(res, D3D12_RESOURCE_STATE_COPY_SOURCE, kAtmoSrvState);
            cmd_list_->ResourceBarrier(1, &toSrv);
            cmd_list_->Close();
            ID3D12CommandList* lists[] = {cmd_list_.Get()};
            queue_->ExecuteCommandLists(1, lists);
            WaitForGpu();

            const uint8_t* mapped = nullptr;
            D3D12_RANGE rr{0, static_cast<SIZE_T>(total_bytes)};
            if (FAILED(rb->Map(0, &rr, reinterpret_cast<void**>(const_cast<uint8_t**>(&mapped)))) || !mapped) {
                return false;
            }
            dst.resize(static_cast<size_t>(w) * h * d * 4u);
            const size_t slice_pitch = static_cast<size_t>(fp.Footprint.RowPitch) * static_cast<size_t>(h);
            for (uint32_t z = 0u; z < d; ++z) {
                for (uint32_t y = 0u; y < h; ++y) {
                    const uint16_t* row = reinterpret_cast<const uint16_t*>(
                        mapped + static_cast<size_t>(z) * slice_pitch + static_cast<size_t>(y) * fp.Footprint.RowPitch);
                    float* out_row = dst.data() + ((static_cast<size_t>(z) * h + y) * w) * 4u;
                    for (uint32_t x = 0u; x < w * 4u; ++x) out_row[x] = halfToFloat(row[x]);
                }
            }
            D3D12_RANGE wr{0, 0};
            rb->Unmap(0, &wr);
            return true;
        };
        WaitForGpu();
        out_luts.trans_w = 256u; out_luts.trans_h = 64u;
        out_luts.ms_w = 32u; out_luts.ms_h = 32u;
        out_luts.aerial_w = 32u; out_luts.aerial_h = 32u; out_luts.aerial_d = 32u;
        out_luts.valid = readTex(sky_trans_lut_tex_.Get(), 256u, 64u, 1u, out_luts.transmittance_rgba) &&
                         readTex(sky_ms_lut_tex_.Get(), 32u, 32u, 1u, out_luts.multiscatter_rgba) &&
                         readTex(sky_aerial_lut_tex_.Get(), 32u, 32u, 32u, out_luts.aerial_rgba);
        return out_luts.valid;
    }

    // ---- Global SDF, Surface Cache & Sparse Brick SDF GI ----
    bool UploadGlobalSDF(const FVioGlobalSDF& sdf) override {
        if (!initialized_ || !sdf.IsBuilt()) return false;
        cached_sdf_ = sdf;
        has_global_sdf_ = true;
        const int rx = sdf.ResX(), ry = sdf.ResY(), rz = sdf.ResZ();
        const auto& vox = sdf.Voxels();
        if (device_ && rx > 0 && ry > 0 && rz > 0 && vox.size() >= static_cast<size_t>(rx) * ry * rz) {
            WaitForGpu();
            auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            D3D12_RESOURCE_DESC t3d{};
            t3d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
            t3d.Width = static_cast<UINT64>(rx); t3d.Height = static_cast<UINT>(ry); t3d.DepthOrArraySize = static_cast<UINT16>(rz);
            t3d.MipLevels = 1; t3d.Format = DXGI_FORMAT_R32_FLOAT; t3d.SampleDesc.Count = 1;
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
            device_->GetCopyableFootprints(&t3d, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
            ComPtr<ID3D12Resource> new_tex, stg;
            auto stg_rd = MakeBufferDesc(total_bytes);
            if (SUCCEEDED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &t3d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&new_tex))) &&
                SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &stg_rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&stg)))) {
                uint8_t* mp = nullptr;
                if (SUCCEEDED(stg->Map(0, nullptr, reinterpret_cast<void**>(&mp))) && mp) {
                    const size_t slice_pitch = static_cast<size_t>(fp.Footprint.RowPitch) * static_cast<size_t>(ry);
                    for (int z = 0; z < rz; ++z) {
                        for (int y = 0; y < ry; ++y) {
                            std::memcpy(mp + static_cast<size_t>(z) * slice_pitch + static_cast<size_t>(y) * fp.Footprint.RowPitch,
                                        vox.data() + static_cast<size_t>((z * ry + y) * rx),
                                        static_cast<size_t>(rx) * sizeof(float));
                        }
                    }
                    stg->Unmap(0, nullptr);
                }
                cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
                D3D12_TEXTURE_COPY_LOCATION src{stg.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}; src.PlacedFootprint = fp;
                D3D12_TEXTURE_COPY_LOCATION dst{new_tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                // Issue #145: Pixel shader viogi_composite_ps also samples g_global_sdf_tex for 5% DFAO!
                auto toSr = MakeTransition(new_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &toSr);
                cmd_list_->Close();
                ID3D12CommandList* lists[] = {cmd_list_.Get()};
                queue_->ExecuteCommandLists(1, lists);
                WaitForGpu();
                global_sdf_tex_ = std::move(new_tex);
                if (global_sdf_srv_index_ == 0u) global_sdf_srv_index_ = next_srv_index_++;
                D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
                srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                srv.Format = DXGI_FORMAT_R32_FLOAT; srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D; srv.Texture3D.MipLevels = 1;
                D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                h.ptr += static_cast<SIZE_T>(global_sdf_srv_index_) * srv_step_;
                device_->CreateShaderResourceView(global_sdf_tex_.Get(), &srv, h);
                const FVector sbmin = sdf.BoundsMin();
                const FVector sbmax = sdf.BoundsMax();
                sdf_gi_cb_cpu_.bmin[0] = static_cast<float>(sbmin.X);
                sdf_gi_cb_cpu_.bmin[1] = static_cast<float>(sbmin.Y);
                sdf_gi_cb_cpu_.bmin[2] = static_cast<float>(sbmin.Z);
                sdf_gi_cb_cpu_.bmin[3] = 1.0f;
                sdf_gi_cb_cpu_.bmax[0] = static_cast<float>(sbmax.X);
                sdf_gi_cb_cpu_.bmax[1] = static_cast<float>(sbmax.Y);
                sdf_gi_cb_cpu_.bmax[2] = static_cast<float>(sbmax.Z);
                for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) sdf_gi_cb_dirty_[s] = true;
            }
        }
        return true;
    }

    bool UploadSparseSdfAndRadianceCache(const FVioSparseSdfBrickGrid& sdf,
                                         const FVioRadianceCache& cache) override {
        if (!initialized_) return false;
        WaitForGpu();
        has_sparse_sdf_ = sdf.IsBuilt() || cache.ProbeCount() > 0;
        const auto& bricks = sdf.Bricks();
        sparse_brick_count_ = static_cast<uint32_t>(bricks.size());
        sparse_probe_count_ = static_cast<uint32_t>(cache.ProbeCount());

        // Build 2048-bucket O(1) spatial hash table matching Metal 3 & Vulkan 1.3
        constexpr uint32_t kHashBuckets = 2048u;
        constexpr uint32_t kHashMask = kHashBuckets - 1u;
        const float cell_sz = std::max(cache.CellSizeCm(), 10.0f);
        std::vector<std::vector<uint32_t>> buckets(kHashBuckets);
        const auto& probes = cache.Probes();
        for (uint32_t i = 0; i < static_cast<uint32_t>(probes.size()); ++i) {
            int32_t cx = static_cast<int32_t>(std::floor(probes[i].position.X / cell_sz));
            int32_t cy = static_cast<int32_t>(std::floor(probes[i].position.Y / cell_sz));
            int32_t cz = static_cast<int32_t>(std::floor(probes[i].position.Z / cell_sz));
            buckets[HashProbeCell3D(cx, cy, cz, kHashMask)].push_back(i);
        }
        std::vector<GpuProbeHashCell> hash_cells(kHashBuckets);
        std::vector<uint32_t> flat_probe_idxs;
        for (uint32_t b = 0; b < kHashBuckets; ++b) {
            hash_cells[b].start = static_cast<uint32_t>(flat_probe_idxs.size());
            hash_cells[b].count = static_cast<uint32_t>(buckets[b].size());
            flat_probe_idxs.insert(flat_probe_idxs.end(), buckets[b].begin(), buckets[b].end());
        }
        if (flat_probe_idxs.empty()) flat_probe_idxs.push_back(0u);

        std::vector<GpuRadianceProbe> gpu_probes(std::max<size_t>(1u, probes.size()));
        for (size_t i = 0; i < probes.size(); ++i) {
            gpu_probes[i].pos_conf[0] = static_cast<float>(probes[i].position.X);
            gpu_probes[i].pos_conf[1] = static_cast<float>(probes[i].position.Y);
            gpu_probes[i].pos_conf[2] = static_cast<float>(probes[i].position.Z);
            gpu_probes[i].pos_conf[3] = probes[i].confidence;
            gpu_probes[i].normal_oct[0] = static_cast<float>(probes[i].surface_normal.X);
            gpu_probes[i].normal_oct[1] = static_cast<float>(probes[i].surface_normal.Y);
            gpu_probes[i].normal_oct[2] = static_cast<float>(probes[i].surface_normal.Z);
            gpu_probes[i].sh_l0[0] = probes[i].sh_l0.R;
            gpu_probes[i].sh_l0[1] = probes[i].sh_l0.G;
            gpu_probes[i].sh_l0[2] = probes[i].sh_l0.B;
            gpu_probes[i].sh_l0[3] = 1.0f;
        }

        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto upVec = [&](const void* data, size_t bytes, ComPtr<ID3D12Resource>& dst) {
            auto rd = MakeBufferDesc(std::max<UINT64>(bytes, 16u));
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                           D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&dst)))) {
                void* p = nullptr;
                if (SUCCEEDED(dst->Map(0, nullptr, &p))) { std::memcpy(p, data, bytes); dst->Unmap(0, nullptr); }
            }
        };
        upVec(gpu_probes.data(), gpu_probes.size() * sizeof(GpuRadianceProbe), sparse_probes_buf_);
        upVec(hash_cells.data(), hash_cells.size() * sizeof(GpuProbeHashCell), sparse_hash_buf_);
        upVec(flat_probe_idxs.data(), flat_probe_idxs.size() * sizeof(uint32_t), sparse_probe_idx_buf_);

        int32_t min_bx = 0, min_by = 0, min_bz = 0, max_bx = 0, max_by = 0, max_bz = 0;
        if (!bricks.empty()) {
            min_bx = max_bx = bricks[0].bx;
            min_by = max_by = bricks[0].by;
            min_bz = max_bz = bricks[0].bz;
            for (const auto& br : bricks) {
                min_bx = std::min(min_bx, br.bx); max_bx = std::max(max_bx, br.bx);
                min_by = std::min(min_by, br.by); max_by = std::max(max_by, br.by);
                min_bz = std::min(min_bz, br.bz); max_bz = std::max(max_bz, br.bz);
            }
            const uint32_t gx = static_cast<uint32_t>(std::max(1, max_bx - min_bx + 1));
            const uint32_t gy = static_cast<uint32_t>(std::max(1, max_by - min_by + 1));
            const uint32_t gz = static_cast<uint32_t>(std::max(1, max_bz - min_bz + 1));
            std::vector<uint32_t> table(static_cast<size_t>(gx) * gy * gz, 0xFFFFFFFFu);
            std::vector<float> pool(bricks.size() * 512u);
            for (size_t i = 0; i < bricks.size(); ++i) {
                std::memcpy(pool.data() + i * 512u, bricks[i].sdf, sizeof(float) * 512u);
                const uint32_t tx = static_cast<uint32_t>(bricks[i].bx - min_bx);
                const uint32_t ty = static_cast<uint32_t>(bricks[i].by - min_by);
                const uint32_t tz = static_cast<uint32_t>(bricks[i].bz - min_bz);
                table[(tz * gy + ty) * gx + tx] = static_cast<uint32_t>(i);
            }
            upVec(table.data(), table.size() * sizeof(uint32_t), sparse_brick_table_buf_);
            upVec(pool.data(), pool.size() * sizeof(float), sparse_brick_pool_buf_);
            if (sparse_sdf_cb_) {
                SparseSdfCBData scb{};
                const float vsz = std::max(sdf.VoxelSizeCm(), 1.0f);
                scb.grid_min_voxel[0] = static_cast<float>(min_bx * 8) * vsz;
                scb.grid_min_voxel[1] = static_cast<float>(min_by * 8) * vsz;
                scb.grid_min_voxel[2] = static_cast<float>(min_bz * 8) * vsz;
                scb.grid_min_voxel[3] = vsz;
                scb.brick_min_cnt[0] = min_bx; scb.brick_min_cnt[1] = min_by; scb.brick_min_cnt[2] = min_bz; scb.brick_min_cnt[3] = static_cast<int32_t>(bricks.size());
                scb.brick_grid_dims[0] = gx; scb.brick_grid_dims[1] = gy; scb.brick_grid_dims[2] = gz; scb.brick_grid_dims[3] = 1u;
                scb.probe_params[0] = cell_sz; scb.probe_params[1] = static_cast<float>(probes.size());
                scb.probe_params[2] = static_cast<float>(kHashMask); scb.probe_params[3] = (probes.size() > 0u) ? 1.0f : 0.0f;
                void* p = nullptr;
                if (SUCCEEDED(sparse_sdf_cb_->Map(0, nullptr, &p)) && p) { std::memcpy(p, &scb, sizeof(scb)); sparse_sdf_cb_->Unmap(0, nullptr); }
            }
        } else {
            uint32_t empty_t = 0xFFFFFFFFu;
            float empty_p = 100.0f;
            upVec(&empty_t, sizeof(empty_t), sparse_brick_table_buf_);
            upVec(&empty_p, sizeof(empty_p), sparse_brick_pool_buf_);
            if (sparse_sdf_cb_) {
                SparseSdfCBData scb{};
                scb.grid_min_voxel[3] = 25.0f;
                scb.brick_grid_dims[0] = 1u; scb.brick_grid_dims[1] = 1u; scb.brick_grid_dims[2] = 1u; scb.brick_grid_dims[3] = 0u;
                scb.probe_params[0] = cell_sz; scb.probe_params[1] = static_cast<float>(probes.size());
                scb.probe_params[2] = static_cast<float>(kHashMask); scb.probe_params[3] = (probes.size() > 0u) ? 1.0f : 0.0f;
                void* p = nullptr;
                if (SUCCEEDED(sparse_sdf_cb_->Map(0, nullptr, &p)) && p) { std::memcpy(p, &scb, sizeof(scb)); sparse_sdf_cb_->Unmap(0, nullptr); }
            }
        }
        return true;
    }

    bool UploadSurfaceCacheProbes(const FVector& bounds_min,
                                  const FVector& bounds_max,
                                  int nx, int ny, int nz,
                                  const std::vector<FVioSHIrradiance>& probes,
                                  float sky_occ_strength = 0.85f) override {
        if (!initialized_) return false;
        auto writeScCb = [&](bool enabled) {
            surface_cache_cb_cpu_ = SurfaceCacheCBData{};
            surface_cache_cb_cpu_.bmin[0] = static_cast<float>(bounds_min.X);
            surface_cache_cb_cpu_.bmin[1] = static_cast<float>(bounds_min.Y);
            surface_cache_cb_cpu_.bmin[2] = static_cast<float>(bounds_min.Z);
            surface_cache_cb_cpu_.bmin[3] = enabled ? 1.0f : 0.0f;
            surface_cache_cb_cpu_.bmax[0] = static_cast<float>(bounds_max.X);
            surface_cache_cb_cpu_.bmax[1] = static_cast<float>(bounds_max.Y);
            surface_cache_cb_cpu_.bmax[2] = static_cast<float>(bounds_max.Z);
            surface_cache_cb_cpu_.bmax[3] = sky_occ_strength;
            surface_cache_cb_cpu_.dims[0] = static_cast<uint32_t>(std::max(0, nx));
            surface_cache_cb_cpu_.dims[1] = static_cast<uint32_t>(std::max(0, ny));
            surface_cache_cb_cpu_.dims[2] = static_cast<uint32_t>(std::max(0, nz));
            for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) surface_cache_cb_dirty_[s] = true;
        };
        if (nx <= 0 || ny <= 0 || nz <= 0) {
            surface_cache_enabled_ = false;
            surface_cache_probes_.clear();
            writeScCb(false);
            return false;
        }
        const size_t total = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
        if (probes.size() < total) {
            surface_cache_enabled_ = false;
            writeScCb(false);
            return false;
        }
        surface_cache_bmin_ = bounds_min;
        surface_cache_bmax_ = bounds_max;
        surface_cache_dims_[0] = nx; surface_cache_dims_[1] = ny; surface_cache_dims_[2] = nz;
        surface_cache_sky_occ_ = sky_occ_strength;
        surface_cache_probes_ = probes;
        surface_cache_enabled_ = true;
        writeScCb(true);

        if (device_ && cmd_alloc_ && cmd_list_ && queue_) {
            WaitForGpu();
            if (!EnsureProbeShTextures(nx, ny, nz)) return false;
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            std::vector<ComPtr<ID3D12Resource>> stagings(4);
            D3D12_RESOURCE_DESC t3d = probe_sh_tex_[0]->GetDesc();
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
            UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
            device_->GetCopyableFootprints(&t3d, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
            cmd_alloc_->Reset();
            cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
            constexpr D3D12_RESOURCE_STATES kProbeSrvState =
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            bool any_ok = true;
            for (int k = 0; k < 4; ++k) {
                auto up_rd = MakeBufferDesc(total_bytes);
                if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &up_rd,
                                                            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                            IID_PPV_ARGS(&stagings[k])))) { any_ok = false; break; }
                uint8_t* mapped = nullptr;
                if (SUCCEEDED(stagings[k]->Map(0, nullptr, reinterpret_cast<void**>(&mapped))) && mapped) {
                    const size_t slice_pitch = static_cast<size_t>(fp.Footprint.RowPitch) * static_cast<size_t>(ny);
                    for (int z = 0; z < nz; ++z) {
                        for (int y = 0; y < ny; ++y) {
                            uint16_t* dst = reinterpret_cast<uint16_t*>(mapped + static_cast<size_t>(z) * slice_pitch +
                                                                        static_cast<size_t>(y) * fp.Footprint.RowPitch);
                            for (int x = 0; x < nx; ++x) {
                                const auto& pr = probes[static_cast<size_t>((z * ny + y) * nx + x)];
                                dst[x * 4 + 0] = FloatToHalfDX12(pr.sh[k][0]);
                                dst[x * 4 + 1] = FloatToHalfDX12(pr.sh[k][1]);
                                dst[x * 4 + 2] = FloatToHalfDX12(pr.sh[k][2]);
                                dst[x * 4 + 3] = FloatToHalfDX12(pr.sh[k][3]);
                            }
                        }
                    }
                    stagings[k]->Unmap(0, nullptr);
                }
                auto toCd = MakeTransition(probe_sh_tex_[k].Get(), kProbeSrvState, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd_list_->ResourceBarrier(1, &toCd);
                D3D12_TEXTURE_COPY_LOCATION src{stagings[k].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                src.PlacedFootprint = fp;
                D3D12_TEXTURE_COPY_LOCATION dst{probe_sh_tex_[k].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                auto toSrv = MakeTransition(probe_sh_tex_[k].Get(), D3D12_RESOURCE_STATE_COPY_DEST, kProbeSrvState);
                cmd_list_->ResourceBarrier(1, &toSrv);
            }
            cmd_list_->Close();
            if (any_ok) {
                ID3D12CommandList* lists[] = {cmd_list_.Get()};
                queue_->ExecuteCommandLists(1, lists);
                WaitForGpu();
            }
        }
        return true;
    }

    bool UploadPointShadowInfo(const GpuPointShadowInfo& info,
                               const GpuPointShadowFaceMatrices& mats) override {
        if (!initialized_) return false;
        point_shadow_info_ = info;
        point_shadow_mats_ = mats;
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) point_shadow_cb_dirty_[s] = true;
        const uint32_t cnt = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.f, info.near_far_cnt[2])), 4u);
        if (cnt > 0u) {
            EnsurePointShadowResources();
        }
        return true;
    }

    bool UploadMpcUniforms(const GpuMpcUniforms& mpc) override {
        if (!initialized_) return false;
        mpc_uniforms_ = mpc;
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) mpc_cb_dirty_[s] = true;
        return true;
    }

    // ---- Clustered Forward+ Lights & RVT ----
    bool UploadClusteredLights(const std::vector<GpuClusteredLight>& lights) override {
        if (!initialized_) return false;
        restir_lights_explicit_ = false;
        const size_t new_cnt = std::min<size_t>(lights.size(), 1024u);
        const bool same = (new_cnt == clustered_lights_.size()) &&
                          (new_cnt == 0u || std::memcmp(clustered_lights_.data(), lights.data(), new_cnt * sizeof(GpuClusteredLight)) == 0);
        if (same) return true;
        clustered_lights_.assign(lights.begin(), lights.begin() + new_cnt);
        if (new_cnt > 0u && device_ && clustered_lights_buf_) {
            WaitForGpu();
            const UINT64 bytes = new_cnt * sizeof(GpuClusteredLight);
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto srd = MakeBufferDesc(bytes);
            ComPtr<ID3D12Resource> stg;
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &srd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&stg)))) {
                void* p = nullptr;
                if (SUCCEEDED(stg->Map(0, nullptr, &p)) && p) { std::memcpy(p, clustered_lights_.data(), static_cast<size_t>(bytes)); stg->Unmap(0, nullptr); }
                cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
                auto toCd = MakeTransition(clustered_lights_buf_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd_list_->ResourceBarrier(1, &toCd);
                cmd_list_->CopyBufferRegion(clustered_lights_buf_.Get(), 0, stg.Get(), 0, bytes);
                auto toSr = MakeTransition(clustered_lights_buf_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
                cmd_list_->ResourceBarrier(1, &toSr);
                cmd_list_->Close();
                ID3D12CommandList* lists[] = {cmd_list_.Get()};
                queue_->ExecuteCommandLists(1, lists);
                WaitForGpu();
            }
        }
        return true;
    }

    bool UploadRuntimeVirtualTexture(const uint32_t* page_table_rgba8, uint32_t pt_w, uint32_t pt_h,
                                     const uint8_t* phys_atlas_rgba8, uint32_t atlas_w, uint32_t atlas_h,
                                     const GpuRvtUniforms& rvt_u) override {
        if (!initialized_ || !page_table_rgba8 || !phys_atlas_rgba8 || pt_w == 0 || pt_h == 0 || atlas_w == 0 || atlas_h == 0) {
            return false;
        }
        WaitForGpu();
        rvt_uniforms_ = rvt_u;
        vt_page_table_tex_.Reset();
        vt_phys_atlas_tex_.Reset();
        const bool ok1 = UploadTexture2D(DXGI_FORMAT_R8G8B8A8_UNORM, static_cast<int>(pt_w), static_cast<int>(pt_h), 4,
                                         reinterpret_cast<const uint8_t*>(page_table_rgba8), vt_page_table_tex_, vt_page_srv_index_);
        const bool ok2 = UploadTexture2D(DXGI_FORMAT_R8G8B8A8_UNORM, static_cast<int>(atlas_w), static_cast<int>(atlas_h), 4,
                                         phys_atlas_rgba8, vt_phys_atlas_tex_, vt_atlas_srv_index_);
        has_rvt_ = ok1 && ok2;
        substrate_wpo_data_.vt[0] = static_cast<float>(atlas_w);
        substrate_wpo_data_.vt[1] = static_cast<float>(atlas_h);
        substrate_wpo_data_.vt[2] = static_cast<float>(std::max(1u, rvt_u.dims_enabled[2]));
        substrate_wpo_data_.vt[3] = 6.0f;
        return has_rvt_;
    }

    bool ConsumeVirtualTextureFeedback(std::vector<GpuVtFeedbackEntry>& out_entries) override {
        out_entries = std::move(pending_rvt_feedback_);
        pending_rvt_feedback_.clear();
        return has_rvt_ || !out_entries.empty();
    }

    // ---- Volumetric Clouds & Pure-GPU 3D Fluid ----
    bool ConfigureVolumetricClouds(const GpuCloudUniforms& uniforms) override {
        if (!initialized_) return false;
        cloud_uniforms_ = uniforms;
        return true;
    }

    void EnsureFluidTextures(uint32_t nx, uint32_t ny, uint32_t nz) {
        if (fluid_dens_tex_ && fluid_dims_[0] == nx && fluid_dims_[1] == ny && fluid_dims_[2] == nz) return;
        if (fluid_dens_tex_) WaitForGpu();
        fluid_dims_[0] = nx; fluid_dims_[1] = ny; fluid_dims_[2] = nz;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto make3D = [&](DXGI_FORMAT fmt, ComPtr<ID3D12Resource>& tex, uint32_t& srv_i, uint32_t& uav_i) {
            D3D12_RESOURCE_DESC fd{};
            fd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
            fd.Width = nx; fd.Height = ny; fd.DepthOrArraySize = static_cast<UINT16>(nz);
            fd.MipLevels = 1; fd.Format = fmt; fd.SampleDesc.Count = 1;
            fd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            tex.Reset();
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &fd,
                                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                                        nullptr, IID_PPV_ARGS(&tex)))) return;
            if (srv_i == 0u) srv_i = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Format = fmt; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D; sd.Texture3D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            sh.ptr += static_cast<SIZE_T>(srv_i) * srv_step_;
            device_->CreateShaderResourceView(tex.Get(), &sd, sh);
            if (uav_i == 0u) uav_i = next_srv_index_++;
            D3D12_UNORDERED_ACCESS_VIEW_DESC ud{}; ud.Format = fmt; ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D; ud.Texture3D.WSize = nz;
            D3D12_CPU_DESCRIPTOR_HANDLE uh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            uh.ptr += static_cast<SIZE_T>(uav_i) * srv_step_;
            device_->CreateUnorderedAccessView(tex.Get(), nullptr, &ud, uh);
        };
        make3D(DXGI_FORMAT_R16G16B16A16_FLOAT, fluid_dens_tex_, fluid_dens_srv_[0], fluid_dens_uav_[0]);
        make3D(DXGI_FORMAT_R16G16B16A16_FLOAT, fluid_dens_b_,   fluid_dens_srv_[1], fluid_dens_uav_[1]);
        make3D(DXGI_FORMAT_R16G16B16A16_FLOAT, fluid_vel_tex_,  fluid_vel_srv_[0],  fluid_vel_uav_[0]);
        make3D(DXGI_FORMAT_R16G16B16A16_FLOAT, fluid_vel_b_,    fluid_vel_srv_[1],  fluid_vel_uav_[1]);
        make3D(DXGI_FORMAT_R32_FLOAT,          fluid_div_tex_,  fluid_div_srv_,     fluid_div_uav_);
        make3D(DXGI_FORMAT_R32_FLOAT,          fluid_pres_tex_, fluid_pres_srv_[0], fluid_pres_uav_[0]);
        make3D(DXGI_FORMAT_R32_FLOAT,          fluid_pres_b_,   fluid_pres_srv_[1], fluid_pres_uav_[1]);
    }

    bool UploadFluidVolume3D(int nx, int ny, int nz, const float* rgba32f,
                             const GpuFluidVolumeUniforms& uniforms) override {
        if (!initialized_ || nx <= 0 || ny <= 0 || nz <= 0 || !rgba32f) return false;
        fluid_uniforms_ = uniforms;
        EnsureFluidTextures(static_cast<uint32_t>(nx), static_cast<uint32_t>(ny), static_cast<uint32_t>(nz));
        if (fluid_dens_tex_) {
            WaitForGpu();
            D3D12_RESOURCE_DESC fd = fluid_dens_tex_->GetDesc();
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
            device_->GetCopyableFootprints(&fd, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto srd = MakeBufferDesc(total_bytes);
            ComPtr<ID3D12Resource> stg;
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &srd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&stg)))) {
                auto f2h = [](float f) -> uint16_t {
                    uint32_t x; std::memcpy(&x, &f, 4);
                    uint32_t sign = (x >> 16) & 0x8000u; int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
                    uint32_t mant = x & 0x7FFFFFu;
                    if (exp <= 0) return static_cast<uint16_t>(sign);
                    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
                    return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
                };
                uint8_t* mp = nullptr;
                if (SUCCEEDED(stg->Map(0, nullptr, reinterpret_cast<void**>(&mp))) && mp) {
                    const size_t slice_pitch = static_cast<size_t>(fp.Footprint.RowPitch) * static_cast<size_t>(ny);
                    for (int z = 0; z < nz; ++z) {
                        for (int y = 0; y < ny; ++y) {
                            uint16_t* dst = reinterpret_cast<uint16_t*>(mp + static_cast<size_t>(z) * slice_pitch + static_cast<size_t>(y) * fp.Footprint.RowPitch);
                            const float* src = rgba32f + static_cast<size_t>((z * ny + y) * nx) * 4u;
                            for (int x = 0; x < nx * 4; ++x) dst[x] = f2h(src[x]);
                        }
                    }
                    stg->Unmap(0, nullptr);
                }
                cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
                auto toCd = MakeTransition(fluid_dens_tex_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd_list_->ResourceBarrier(1, &toCd);
                D3D12_TEXTURE_COPY_LOCATION sl{stg.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}; sl.PlacedFootprint = fp;
                D3D12_TEXTURE_COPY_LOCATION dl{fluid_dens_tex_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                cmd_list_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
                auto toSr = MakeTransition(fluid_dens_tex_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &toSr);
                cmd_list_->Close();
                ID3D12CommandList* lists[] = {cmd_list_.Get()};
                queue_->ExecuteCommandLists(1, lists);
                WaitForGpu();
            }
        }
        has_fluid_ = true;
        return true;
    }

    bool StepFluidSim3DGpu(const GpuFluidStepParams& step,
                           const GpuFluidVolumeUniforms& uniforms,
                           bool reset) override {
        if (!initialized_) return false;
        if (reset) fluid_step_count_ = 0u;
        fluid_uniforms_ = uniforms;
        const uint32_t nx = std::max(4u, step.dims[0]);
        const uint32_t ny = std::max(4u, step.dims[1]);
        const uint32_t nz = std::max(4u, step.dims[2]);
        EnsureFluidTextures(nx, ny, nz);
        EnsureFluid3DPipelines();
        if (fluid_rs_ && fluid_inject_pso_ && fluid_advect_pso_ && fluid_div_pso_ && fluid_jacobi_pso_ && fluid_project_pso_ &&
            fluid_dens_tex_ && fluid_dens_b_ && fluid_vel_tex_ && fluid_vel_b_ && fluid_div_tex_ && fluid_pres_tex_ && fluid_pres_b_) {
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto cbrd = MakeBufferDesc(256u);
            ComPtr<ID3D12Resource> cb;
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &cbrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cb)))) {
                FluidSimCBData fcb{};
                fcb.dims[0] = nx; fcb.dims[1] = ny; fcb.dims[2] = nz; fcb.dims[3] = std::max(1u, std::min(step.dims[3], 8u));
                std::memcpy(fcb.params, step.sim_params, 16);
                std::memcpy(fcb.inj_pos_r, step.inj_pos_r, 16);
                std::memcpy(fcb.inj_val, step.inj_val, 16);
                void* p = nullptr; if (SUCCEEDED(cb->Map(0, nullptr, &p)) && p) { std::memcpy(p, &fcb, sizeof(fcb)); cb->Unmap(0, nullptr); }

                const UINT gx = (nx + 3u) / 4u, gy = (ny + 3u) / 4u, gz = (nz + 3u) / 4u;
                auto gpuH = [&](uint32_t idx) {
                    D3D12_GPU_DESCRIPTOR_HANDLE h = srv_heap_->GetGPUDescriptorHandleForHeapStart();
                    h.ptr += static_cast<SIZE_T>(idx) * srv_step_;
                    return h;
                };
                constexpr D3D12_RESOURCE_STATES kSR = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                WaitForGpu();
                cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
                ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get()};
                cmd_list_->SetDescriptorHeaps(1, heaps);
                cmd_list_->SetComputeRootSignature(fluid_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, cb->GetGPUVirtualAddress());

                // 1. Inject (A -> B)
                D3D12_RESOURCE_BARRIER b1[2] = {MakeTransition(fluid_dens_b_.Get(), kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                                                MakeTransition(fluid_vel_b_.Get(),  kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
                cmd_list_->ResourceBarrier(2, b1);
                cmd_list_->SetPipelineState(fluid_inject_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(1, gpuH(fluid_dens_srv_[0]));
                cmd_list_->SetComputeRootDescriptorTable(2, gpuH(fluid_vel_srv_[0]));
                cmd_list_->SetComputeRootDescriptorTable(5, gpuH(fluid_dens_uav_[1]));
                cmd_list_->SetComputeRootDescriptorTable(6, gpuH(fluid_vel_uav_[1]));
                cmd_list_->Dispatch(gx, gy, gz);

                // 2. Advect (B -> A)
                D3D12_RESOURCE_BARRIER b2[4] = {MakeTransition(fluid_dens_b_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR),
                                                MakeTransition(fluid_vel_b_.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR),
                                                MakeTransition(fluid_dens_tex_.Get(), kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                                                MakeTransition(fluid_vel_tex_.Get(),  kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
                cmd_list_->ResourceBarrier(4, b2);
                cmd_list_->SetPipelineState(fluid_advect_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(1, gpuH(fluid_dens_srv_[1]));
                cmd_list_->SetComputeRootDescriptorTable(2, gpuH(fluid_vel_srv_[1]));
                cmd_list_->SetComputeRootDescriptorTable(5, gpuH(fluid_dens_uav_[0]));
                cmd_list_->SetComputeRootDescriptorTable(6, gpuH(fluid_vel_uav_[0]));
                cmd_list_->Dispatch(gx, gy, gz);

                // 3. Divergence (vel A -> div)
                D3D12_RESOURCE_BARRIER b3[3] = {MakeTransition(fluid_dens_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR),
                                                MakeTransition(fluid_vel_tex_.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR),
                                                MakeTransition(fluid_div_tex_.Get(),  kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
                cmd_list_->ResourceBarrier(3, b3);
                cmd_list_->SetPipelineState(fluid_div_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(2, gpuH(fluid_vel_srv_[0]));
                cmd_list_->SetComputeRootDescriptorTable(7, gpuH(fluid_div_uav_));
                cmd_list_->Dispatch(gx, gy, gz);

                // 4. Jacobi pressure solve
                auto divToSr = MakeTransition(fluid_div_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR);
                cmd_list_->ResourceBarrier(1, &divToSr);
                cmd_list_->SetPipelineState(fluid_jacobi_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(3, gpuH(fluid_div_srv_));
                int p_src = 0;
                for (uint32_t it = 0; it < fcb.dims[3]; ++it) {
                    int p_dst = 1 - p_src;
                    ID3D12Resource* dst_r = (p_dst == 0) ? fluid_pres_tex_.Get() : fluid_pres_b_.Get();
                    auto toU = MakeTransition(dst_r, kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cmd_list_->ResourceBarrier(1, &toU);
                    cmd_list_->SetComputeRootDescriptorTable(4, gpuH(fluid_pres_srv_[p_src]));
                    cmd_list_->SetComputeRootDescriptorTable(8, gpuH(fluid_pres_uav_[p_dst]));
                    cmd_list_->Dispatch(gx, gy, gz);
                    auto toS = MakeTransition(dst_r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSR);
                    cmd_list_->ResourceBarrier(1, &toS);
                    p_src = p_dst;
                }

                // 5. Project (vel A + pres -> vel B, then copy back to vel A)
                auto vbToU = MakeTransition(fluid_vel_b_.Get(), kSR, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &vbToU);
                cmd_list_->SetPipelineState(fluid_project_pso_.Get());
                cmd_list_->SetComputeRootDescriptorTable(2, gpuH(fluid_vel_srv_[0]));
                cmd_list_->SetComputeRootDescriptorTable(4, gpuH(fluid_pres_srv_[p_src]));
                cmd_list_->SetComputeRootDescriptorTable(6, gpuH(fluid_vel_uav_[1]));
                cmd_list_->Dispatch(gx, gy, gz);
                D3D12_RESOURCE_BARRIER b5[2] = {MakeTransition(fluid_vel_b_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                                                MakeTransition(fluid_vel_tex_.Get(), kSR, D3D12_RESOURCE_STATE_COPY_DEST)};
                cmd_list_->ResourceBarrier(2, b5);
                cmd_list_->CopyResource(fluid_vel_tex_.Get(), fluid_vel_b_.Get());
                D3D12_RESOURCE_BARRIER b6[2] = {MakeTransition(fluid_vel_b_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kSR),
                                                MakeTransition(fluid_vel_tex_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kSR)};
                cmd_list_->ResourceBarrier(2, b6);
                cmd_list_->Close();
                ID3D12CommandList* lists[] = {cmd_list_.Get()};
                queue_->ExecuteCommandLists(1, lists);
                WaitForGpu();
            }
        }
        has_fluid_ = true;
        fluid_step_count_++;
        return true;
    }

    // ---- GPU Ocean Wave & Stockham Radix-2 FFT Ocean Compute ----
    bool StepOceanWaveComputeGpu(const GpuOceanComputeParams& params,
                                 std::vector<float>& out_height_foam_rgba) override {
        if (!initialized_ || params.grid_size == 0) return false;
        EnsureOceanPipelines();
        if (!ocean_wave_pso_) return false;
        const uint32_t N = params.grid_size;
        const UINT64 bytes = static_cast<UINT64>(N) * N * sizeof(float) * 4u;
        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
        ComPtr<ID3D12Resource> cb, out_buf, rb_buf;
        auto cbrd = MakeBufferDesc(256u);
        auto ord = MakeBufferDesc(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto rbrd = MakeBufferDesc(bytes);
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &cbrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cb))) ||
            FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ord, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&out_buf))) ||
            FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rbrd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb_buf)))) {
            return false;
        }
        OceanParamsCBData ocb{N, params.patch_size_cm, params.wind_speed_mps, params.time_s,
                              {params.wind_dir[0], params.wind_dir[1]}, params.choppiness, params.foam_threshold};
        void* cp = nullptr; cb->Map(0, nullptr, &cp); std::memcpy(cp, &ocb, sizeof(ocb)); cb->Unmap(0, nullptr);

        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), ocean_wave_pso_.Get());
        cmd_list_->SetComputeRootSignature(ocean_wave_rs_.Get());
        cmd_list_->SetComputeRootConstantBufferView(0, cb->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootUnorderedAccessView(1, out_buf->GetGPUVirtualAddress());
        cmd_list_->Dispatch((N + 7u) / 8u, (N + 7u) / 8u, 1);
        auto toSrc = MakeTransition(out_buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd_list_->ResourceBarrier(1, &toSrc);
        cmd_list_->CopyResource(rb_buf.Get(), out_buf.Get());
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        out_height_foam_rgba.resize(static_cast<size_t>(N) * N * 4u);
        void* mp = nullptr;
        if (FAILED(rb_buf->Map(0, nullptr, &mp))) return false;
        std::memcpy(out_height_foam_rgba.data(), mp, static_cast<size_t>(bytes));
        rb_buf->Unmap(0, nullptr);
        return true;
    }

    bool StepOceanFftGpu(const GpuOceanFftParams& params,
                         std::vector<float>& out_height_foam_rgba) override {
        if (!initialized_) return false;
        EnsureOceanPipelines();
        if (!ocean_fft_spec_pso_ || !ocean_fft_pass_pso_ || !ocean_fft_final_pso_) return false;
        uint32_t N = params.grid_size;
        if (N < 4u || (N & (N - 1u)) != 0u) return false;
        const UINT64 cplx_bytes = static_cast<UINT64>(N) * N * sizeof(float) * 2u;
        const UINT64 out_bytes = static_cast<UINT64>(N) * N * sizeof(float) * 4u;
        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);

        ComPtr<ID3D12Resource> ocb_buf, spec_a, spec_b, out_buf, rb_buf;
        auto cbrd = MakeBufferDesc(256u);
        auto cplx_rd = MakeBufferDesc(cplx_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto out_rd = MakeBufferDesc(out_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto rb_rd = MakeBufferDesc(out_bytes);
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &cbrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&ocb_buf))) ||
            FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &cplx_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&spec_a))) ||
            FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &cplx_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&spec_b))) ||
            FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &out_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&out_buf))) ||
            FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb_buf)))) {
            return false;
        }
        OceanParamsCBData ocb{N, params.patch_size_cm, params.wind_speed_mps, params.time_s,
                              {params.wind_dir[0], params.wind_dir[1]}, params.choppiness, params.foam_threshold};
        void* cp = nullptr; ocb_buf->Map(0, nullptr, &cp); std::memcpy(cp, &ocb, sizeof(ocb)); ocb_buf->Unmap(0, nullptr);

        uint32_t log2n = 0u;
        for (uint32_t t = N; t > 1u; t >>= 1u) ++log2n;

        std::vector<ComPtr<ID3D12Resource>> pass_cbs;
        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), ocean_fft_spec_pso_.Get());
        cmd_list_->SetComputeRootSignature(ocean_fft_rs_.Get());
        cmd_list_->SetComputeRootConstantBufferView(0, ocb_buf->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootUnorderedAccessView(3, spec_a->GetGPUVirtualAddress());
        cmd_list_->Dispatch((N + 7u) / 8u, (N + 7u) / 8u, 1);

        ID3D12Resource* src = spec_a.Get();
        ID3D12Resource* dst = spec_b.Get();
        D3D12_RESOURCE_STATES src_state = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES dst_state = D3D12_RESOURCE_STATE_COMMON;
        cmd_list_->SetPipelineState(ocean_fft_pass_pso_.Get());
        for (uint32_t dir = 0u; dir < 2u; ++dir) {
            for (uint32_t st = 0u; st < log2n; ++st) {
                D3D12_RESOURCE_BARRIER bars[2]{};
                UINT nb = 0u;
                if (src_state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
                    bars[nb++] = MakeTransition(src, src_state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    src_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                }
                if (dst_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
                    bars[nb++] = MakeTransition(dst, dst_state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dst_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                }
                if (nb > 0u) cmd_list_->ResourceBarrier(nb, bars);
                ComPtr<ID3D12Resource> pcb;
                device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &cbrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&pcb));
                OceanFftPassCBData pd{N, st, dir, 0u};
                void* pp = nullptr; pcb->Map(0, nullptr, &pp); std::memcpy(pp, &pd, sizeof(pd)); pcb->Unmap(0, nullptr);
                cmd_list_->SetComputeRootConstantBufferView(1, pcb->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(2, src->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(3, dst->GetGPUVirtualAddress());
                cmd_list_->Dispatch((N + 7u) / 8u, (N + 7u) / 8u, 1);
                pass_cbs.push_back(std::move(pcb));
                std::swap(src, dst);
                std::swap(src_state, dst_state);
            }
        }

        if (src_state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
            auto toSrv = MakeTransition(src, src_state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            cmd_list_->ResourceBarrier(1, &toSrv);
        }
        cmd_list_->SetPipelineState(ocean_fft_final_pso_.Get());
        cmd_list_->SetComputeRootConstantBufferView(0, ocb_buf->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootShaderResourceView(2, src->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootUnorderedAccessView(4, out_buf->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootShaderResourceView(5, src->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootShaderResourceView(6, src->GetGPUVirtualAddress());
        cmd_list_->Dispatch((N + 7u) / 8u, (N + 7u) / 8u, 1);

        auto toSrc = MakeTransition(out_buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd_list_->ResourceBarrier(1, &toSrc);
        cmd_list_->CopyResource(rb_buf.Get(), out_buf.Get());
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        out_height_foam_rgba.resize(static_cast<size_t>(N) * N * 4u);
        void* mp = nullptr;
        if (FAILED(rb_buf->Map(0, nullptr, &mp))) return false;
        std::memcpy(out_height_foam_rgba.data(), mp, static_cast<size_t>(out_bytes));
        rb_buf->Unmap(0, nullptr);
        return true;
    }

    // ---- Wave 7/8 GPU XPBD Cloth & Groom Hair Solvers ----
    bool SupportsGpuClothAndHair() const override {
        return initialized_ && device_ != nullptr && !hlsl_source_.empty();
    }

    bool StepClothXpbdGpu(const GpuClothStepParams& params,
                          const std::vector<GpuClothConstraint>& constraints,
                          std::vector<GpuClothParticle>& io_particles) override {
        if (!SupportsGpuClothAndHair() || io_particles.empty()) return false;
        EnsureClothHairPipelines();
        if (!cloth_predict_pso_ || !cloth_solve_pso_ || !cloth_apply_pso_) return false;
        const uint32_t np = static_cast<uint32_t>(io_particles.size());
        const uint32_t nc = static_cast<uint32_t>(constraints.size());
        const uint32_t iters = std::clamp(params.counts[2], 1u, 16u);
        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);

        const UINT64 pbytes = sizeof(GpuClothParticle) * np;
        const UINT64 cbytes = std::max<UINT64>(sizeof(GpuClothConstraint) * nc, 16u);
        const UINT64 corr_bytes = sizeof(int32_t) * 4u * np;

        ComPtr<ID3D12Resource> cb, p_up, p_gpu, c_gpu, corr_gpu, rb;
        auto cbrd = MakeBufferDesc(256u);
        auto prd_up = MakeBufferDesc(pbytes);
        auto prd_gpu = MakeBufferDesc(pbytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto crd = MakeBufferDesc(cbytes);
        auto corrd = MakeBufferDesc(corr_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &cbrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cb))) ||
            FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &prd_up, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&p_up))) ||
            FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &prd_gpu, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&p_gpu))) ||
            FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &crd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&c_gpu))) ||
            FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &corrd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&corr_gpu))) ||
            FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &prd_up, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))) {
            return false;
        }
        ClothHairCBData cbd{};
        std::memcpy(cbd.gravity_dt, params.gravity_dt, 16);
        std::memcpy(cbd.wind_param, params.wind_turb, 16);
        std::memcpy(cbd.sphere_col, params.sphere_col, 16);
        cbd.counts[0] = np; cbd.counts[1] = nc; cbd.counts[2] = iters; cbd.counts[3] = params.counts[3];
        void* mp = nullptr;
        cb->Map(0, nullptr, &mp); std::memcpy(mp, &cbd, sizeof(cbd)); cb->Unmap(0, nullptr);
        p_up->Map(0, nullptr, &mp); std::memcpy(mp, io_particles.data(), static_cast<size_t>(pbytes)); p_up->Unmap(0, nullptr);
        c_gpu->Map(0, nullptr, &mp);
        if (nc > 0) std::memcpy(mp, constraints.data(), static_cast<size_t>(sizeof(GpuClothConstraint) * nc));
        else std::memset(mp, 0, 16);
        c_gpu->Unmap(0, nullptr);

        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        cmd_list_->CopyBufferRegion(p_gpu.Get(), 0, p_up.Get(), 0, pbytes);
        auto toUav = MakeTransition(p_gpu.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd_list_->ResourceBarrier(1, &toUav);

        cmd_list_->SetComputeRootSignature(cloth_rs_.Get());
        cmd_list_->SetComputeRootConstantBufferView(0, cb->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootUnorderedAccessView(1, p_gpu->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootShaderResourceView(2, c_gpu->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootUnorderedAccessView(3, corr_gpu->GetGPUVirtualAddress());

        cmd_list_->SetPipelineState(cloth_predict_pso_.Get());
        cmd_list_->Dispatch((np + 63u) / 64u, 1, 1);

        if (nc > 0) {
            for (uint32_t it = 0; it < iters; ++it) {
                D3D12_RESOURCE_BARRIER u1[2] = {MakeUavBarrier(p_gpu.Get()), MakeUavBarrier(corr_gpu.Get())};
                cmd_list_->ResourceBarrier(2, u1);
                cmd_list_->SetPipelineState(cloth_solve_pso_.Get());
                cmd_list_->Dispatch((nc + 63u) / 64u, 1, 1);
                D3D12_RESOURCE_BARRIER u2 = MakeUavBarrier(corr_gpu.Get());
                cmd_list_->ResourceBarrier(1, &u2);
                cmd_list_->SetPipelineState(cloth_apply_pso_.Get());
                cmd_list_->Dispatch((np + 63u) / 64u, 1, 1);
            }
        }
        auto toSrc = MakeTransition(p_gpu.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd_list_->ResourceBarrier(1, &toSrc);
        cmd_list_->CopyBufferRegion(rb.Get(), 0, p_gpu.Get(), 0, pbytes);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        if (FAILED(rb->Map(0, nullptr, &mp))) return false;
        std::memcpy(io_particles.data(), mp, static_cast<size_t>(pbytes));
        rb->Unmap(0, nullptr);
        return true;
    }

    bool StepGroomHairGpu(const GpuHairStepParams& params,
                          const std::vector<GpuHairPoint>& rest_points,
                          std::vector<GpuHairPoint>& io_points) override {
        if (!SupportsGpuClothAndHair() || rest_points.empty() || io_points.size() != rest_points.size()) return false;
        EnsureClothHairPipelines();
        if (!hair_sim_pso_) return false;
        const uint32_t strands = params.counts[0];
        if (strands == 0u) return false;
        const UINT64 bytes = sizeof(GpuHairPoint) * io_points.size();
        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);

        ComPtr<ID3D12Resource> cb, r_gpu, p_up, p_gpu, rb;
        auto cbrd = MakeBufferDesc(256u);
        auto up_rd = MakeBufferDesc(bytes);
        auto gpu_rd = MakeBufferDesc(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &cbrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cb))) ||
            FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &up_rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&r_gpu))) ||
            FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &up_rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&p_up))) ||
            FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &gpu_rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&p_gpu))) ||
            FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &up_rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))) {
            return false;
        }
        ClothHairCBData cbd{};
        std::memcpy(cbd.gravity_dt, params.gravity_dt, 16);
        std::memcpy(cbd.wind_param, params.wind_stiff, 16);
        std::memcpy(cbd.sphere_col, params.sphere_col, 16);
        std::memcpy(cbd.counts, params.counts, 16);
        void* mp = nullptr;
        cb->Map(0, nullptr, &mp); std::memcpy(mp, &cbd, sizeof(cbd)); cb->Unmap(0, nullptr);
        r_gpu->Map(0, nullptr, &mp); std::memcpy(mp, rest_points.data(), static_cast<size_t>(bytes)); r_gpu->Unmap(0, nullptr);
        p_up->Map(0, nullptr, &mp); std::memcpy(mp, io_points.data(), static_cast<size_t>(bytes)); p_up->Unmap(0, nullptr);

        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), hair_sim_pso_.Get());
        cmd_list_->CopyBufferRegion(p_gpu.Get(), 0, p_up.Get(), 0, bytes);
        auto toUav = MakeTransition(p_gpu.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd_list_->ResourceBarrier(1, &toUav);
        cmd_list_->SetComputeRootSignature(hair_rs_.Get());
        cmd_list_->SetComputeRootConstantBufferView(0, cb->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootShaderResourceView(1, r_gpu->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootUnorderedAccessView(2, p_gpu->GetGPUVirtualAddress());
        cmd_list_->Dispatch((strands + 63u) / 64u, 1, 1);
        auto toSrc = MakeTransition(p_gpu.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd_list_->ResourceBarrier(1, &toSrc);
        cmd_list_->CopyBufferRegion(rb.Get(), 0, p_gpu.Get(), 0, bytes);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        if (FAILED(rb->Map(0, nullptr, &mp))) return false;
        std::memcpy(io_points.data(), mp, static_cast<size_t>(bytes));
        rb->Unmap(0, nullptr);
        return true;
    }

    // ---- DXR 1.1 Ray Tracing Capabilities (API vs Dedicated Hardware vs Active Pass) ----
    GpuRayTracingCapabilities GetRayTracingCapabilities() const override {
        GpuRayTracingProbeInput in{};
        in.backend = RHIBackendType::DirectX12;
        in.device_name = device_name_;
        in.available = initialized_ && (device_ != nullptr);
        in.api_supported = (dxr_tier_ >= 11u);
        in.dxr_tier = dxr_tier_;
        in.vendor_id = adapter_vendor_id_;
        in.is_software_adapter = is_warp_adapter_;
        return ClassifyRayTracingCapabilities(in);
    }

    void GetLastRayTracingPassInfo(bool& out_pass_enabled, uint32_t& out_internal_w, uint32_t& out_internal_h) const override {
        out_pass_enabled = last_rt_pass_enabled_;
        out_internal_w = last_rt_internal_w_;
        out_internal_h = last_rt_internal_h_;
    }

    void SetRayTracingResolutionDivisor(uint32_t divisor) override {
        const uint32_t clamped = (divisor >= 4u) ? 4u : 2u;
        if (clamped == rt_res_divisor_) return;
        rt_res_divisor_ = clamped;
        if (initialized_ && device_ && srv_heap_ && width_ > 0 && height_ > 0) {
            WaitForGpu();
            RecreateRtReflAoTargets();
        }
    }

    void SetRayTracingDispatchLimits(const GpuRtDispatchLimits& limits) override {
        rt_dispatch_limits_ = limits;
    }

    bool EnsureDefaultUavScratchBuffer(ComPtr<ID3D12Resource>& buf, UINT64& cap, UINT64 needed) {
        const UINT64 req = std::max<UINT64>((needed + 255ull) & ~255ull, 256ull);
        if (buf && req <= cap) return true;
        const UINT64 new_cap = std::max<UINT64>(req, cap * 2ull);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rd = MakeBufferDesc(new_cap, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        ComPtr<ID3D12Resource> nb;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&nb)))) {
            return false;
        }
        buf = std::move(nb);
        cap = new_cap;
        return true;
    }

    void TrimRtScratchBuffers() {
        // Issue #156: Release Frame-1 burst RT scratch buffers above 4 MB immediately after WaitForGpu()
        if (rt_blas_scratch_ && rt_blas_scratch_cap_ > kMaxPersistentRtScratchBytes) {
            rt_blas_scratch_.Reset();
            rt_blas_scratch_cap_ = 0u;
        }
        if (rt_tlas_scratch_ && rt_tlas_scratch_cap_ > kMaxPersistentRtScratchBytes) {
            rt_tlas_scratch_.Reset();
            rt_tlas_scratch_cap_ = 0u;
        }
    }

    bool BuildRayTracingBLASInternal(const Uuid7& mesh_id, bool allow_update) {
        if (!SupportsRayTracingApi()) return false;
        FlushPendingDefaultUploads();
        WaitForGpu();
        auto it = mesh_cache_.find(mesh_id);
        if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) return false;
        ComPtr<ID3D12Device5> dev5;
        ComPtr<ID3D12GraphicsCommandList4> cl4;
        if (FAILED(device_.As(&dev5)) || FAILED(cmd_list_.As(&cl4))) return false;
        D3D12_RAYTRACING_GEOMETRY_DESC gdesc{};
        gdesc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        gdesc.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        gdesc.Triangles.VertexBuffer.StartAddress = it->second.vb->GetGPUVirtualAddress();
        gdesc.Triangles.VertexBuffer.StrideInBytes = sizeof(GpuVertex);
        gdesc.Triangles.VertexCount = it->second.vertex_count;
        gdesc.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        gdesc.Triangles.IndexBuffer = it->second.ib->GetGPUVirtualAddress();
        gdesc.Triangles.IndexCount = it->second.index_count;
        gdesc.Triangles.IndexFormat = it->second.index_format;
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
        inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        inputs.NumDescs = 1;
        inputs.pGeometryDescs = &gdesc;
        // Issue #156: Static meshes omit ALLOW_UPDATE for smaller BLAS footprint & faster hardware trace!
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE |
                       (allow_update ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                                     : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE);
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
        dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);
        if (prebuild.ResultDataMaxSizeInBytes == 0) return false;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto res_rd = MakeBufferDesc(prebuild.ResultDataMaxSizeInBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        ComPtr<ID3D12Resource> blas;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &res_rd,
                                                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, nullptr, IID_PPV_ARGS(&blas)))) return false;
        if (!EnsureDefaultUavScratchBuffer(rt_blas_scratch_, rt_blas_scratch_cap_, prebuild.ScratchDataSizeInBytes)) return false;
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bdesc{};
        bdesc.DestAccelerationStructureData = blas->GetGPUVirtualAddress();
        bdesc.Inputs = inputs;
        bdesc.ScratchAccelerationStructureData = rt_blas_scratch_->GetGPUVirtualAddress();
        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        cl4->BuildRaytracingAccelerationStructure(&bdesc, 0, nullptr);
        D3D12_RESOURCE_BARRIER uav_b = MakeUavBarrier(blas.Get());
        cmd_list_->ResourceBarrier(1, &uav_b);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        TrimRtScratchBuffers();
        rt_blas_cache_[mesh_id] = std::move(blas);
        rt_blas_updatable_[mesh_id] = allow_update;
        return true;
    }

    bool BuildRayTracingBLAS(const Uuid7& mesh_id) override {
        auto it = mesh_cache_.find(mesh_id);
        const bool is_skinned = (it != mesh_cache_.end() && it->second.is_skinned_inst);
        return BuildRayTracingBLASInternal(mesh_id, is_skinned);
    }

    uint32_t BuildRayTracingBLASBatch(const std::vector<Uuid7>& mesh_ids,
                                      double max_ms,
                                      std::vector<Uuid7>* out_built = nullptr) override {
        if (!SupportsRayTracingApi() || mesh_ids.empty()) return 0u;
        FlushPendingDefaultUploads();
        WaitForGpu();
        ComPtr<ID3D12Device5> dev5;
        ComPtr<ID3D12GraphicsCommandList4> cl4;
        if (FAILED(device_.As(&dev5)) || FAILED(cmd_list_.As(&cl4))) return 0u;
        const auto t_start = std::chrono::steady_clock::now();
        uint32_t built_total = 0u;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);

        struct PendingBlasOp {
            Uuid7 mesh_id;
            bool allow_update = false;
            ComPtr<ID3D12Resource> blas;
            D3D12_RAYTRACING_GEOMETRY_DESC gdesc{};
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
            UINT64 scratch_off = 0;
        };

        size_t idx = 0;
        while (idx < mesh_ids.size()) {
            if (built_total > 0u && max_ms > 0.0) {
                const double elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_start).count();
                if (elapsed_ms >= max_ms) break;
            }
            std::vector<PendingBlasOp> chunk;
            chunk.reserve(64u);
            UINT64 total_scratch = 0u;
            // Issue #156: Cap batch scratch chunk at 32 MB and release after batch finishes (<= 4 MB steady-state)!
            constexpr UINT64 kMaxChunkScratch = 32ull * 1024ull * 1024ull;
            while (idx < mesh_ids.size() && chunk.size() < 64u) {
                const Uuid7 id = mesh_ids[idx++];
                if (rt_blas_cache_.find(id) != rt_blas_cache_.end()) continue;
                auto it = mesh_cache_.find(id);
                if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) continue;

                PendingBlasOp op{};
                op.mesh_id = id;
                op.allow_update = it->second.is_skinned_inst;
                op.gdesc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
                op.gdesc.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
                op.gdesc.Triangles.VertexBuffer.StartAddress = it->second.vb->GetGPUVirtualAddress();
                op.gdesc.Triangles.VertexBuffer.StrideInBytes = sizeof(GpuVertex);
                op.gdesc.Triangles.VertexCount = it->second.vertex_count;
                op.gdesc.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
                op.gdesc.Triangles.IndexBuffer = it->second.ib->GetGPUVirtualAddress();
                op.gdesc.Triangles.IndexCount = it->second.index_count;
                op.gdesc.Triangles.IndexFormat = it->second.index_format;
                op.inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
                op.inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
                op.inputs.NumDescs = 1;
                op.inputs.pGeometryDescs = &op.gdesc;
                op.inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE |
                                  (op.allow_update ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                                                   : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE);
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
                dev5->GetRaytracingAccelerationStructurePrebuildInfo(&op.inputs, &prebuild);
                if (prebuild.ResultDataMaxSizeInBytes == 0) continue;

                const UINT64 scr_aligned = (std::max<UINT64>(prebuild.ScratchDataSizeInBytes, 256ull) + 255ull) & ~255ull;
                if (!chunk.empty() && total_scratch + scr_aligned > kMaxChunkScratch) {
                    --idx;
                    break;
                }
                auto res_rd = MakeBufferDesc(prebuild.ResultDataMaxSizeInBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &res_rd,
                                                            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                                            nullptr, IID_PPV_ARGS(&op.blas)))) {
                    continue;
                }
                op.scratch_off = total_scratch;
                total_scratch += scr_aligned;
                chunk.push_back(std::move(op));
            }
            if (chunk.empty()) continue;
            if (!EnsureDefaultUavScratchBuffer(rt_blas_scratch_, rt_blas_scratch_cap_, total_scratch)) break;

            cmd_alloc_->Reset();
            cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
            std::vector<D3D12_RESOURCE_BARRIER> uav_bars;
            uav_bars.reserve(chunk.size());
            const D3D12_GPU_VIRTUAL_ADDRESS scr_base = rt_blas_scratch_->GetGPUVirtualAddress();
            for (auto& op : chunk) {
                op.inputs.pGeometryDescs = &op.gdesc;
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bdesc{};
                bdesc.DestAccelerationStructureData = op.blas->GetGPUVirtualAddress();
                bdesc.Inputs = op.inputs;
                bdesc.ScratchAccelerationStructureData = scr_base + op.scratch_off;
                cl4->BuildRaytracingAccelerationStructure(&bdesc, 0, nullptr);
                uav_bars.push_back(MakeUavBarrier(op.blas.Get()));
            }
            cmd_list_->ResourceBarrier(static_cast<UINT>(uav_bars.size()), uav_bars.data());
            cmd_list_->Close();
            ID3D12CommandList* lists[] = {cmd_list_.Get()};
            queue_->ExecuteCommandLists(1, lists);
            WaitForGpu();

            for (auto& op : chunk) {
                rt_blas_cache_[op.mesh_id] = std::move(op.blas);
                rt_blas_updatable_[op.mesh_id] = op.allow_update;
                if (out_built) out_built->push_back(op.mesh_id);
                ++built_total;
            }
        }
        TrimRtScratchBuffers();
        return built_total;
    }

    GpuBlasRefitStats LastBlasRefitStats() const override {
        return last_blas_refit_stats_;
    }

    bool RefitRayTracingBLAS(const Uuid7& mesh_id) override {
        if (!SupportsRayTracingApi()) return false;
        FlushPendingDefaultUploads();
        WaitForGpu();
        auto it = mesh_cache_.find(mesh_id);
        auto bit = rt_blas_cache_.find(mesh_id);
        if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) return false;
        auto uit = rt_blas_updatable_.find(mesh_id);
        if (bit == rt_blas_cache_.end() || !bit->second || uit == rt_blas_updatable_.end() || !uit->second) {
            if (!BuildRayTracingBLASInternal(mesh_id, /*allow_update=*/true)) return false;
            bit = rt_blas_cache_.find(mesh_id);
            if (bit == rt_blas_cache_.end() || !bit->second) return false;
        }
        ComPtr<ID3D12Device5> dev5;
        ComPtr<ID3D12GraphicsCommandList4> cl4;
        if (FAILED(device_.As(&dev5)) || FAILED(cmd_list_.As(&cl4))) return false;
        D3D12_RAYTRACING_GEOMETRY_DESC gdesc{};
        gdesc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        gdesc.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        gdesc.Triangles.VertexBuffer.StartAddress = it->second.vb->GetGPUVirtualAddress();
        gdesc.Triangles.VertexBuffer.StrideInBytes = sizeof(GpuVertex);
        gdesc.Triangles.VertexCount = it->second.vertex_count;
        gdesc.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        gdesc.Triangles.IndexBuffer = it->second.ib->GetGPUVirtualAddress();
        gdesc.Triangles.IndexCount = it->second.index_count;
        gdesc.Triangles.IndexFormat = it->second.index_format;
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
        inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        inputs.NumDescs = 1;
        inputs.pGeometryDescs = &gdesc;
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE |
                       D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
        dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);
        inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        const UINT64 parent_scr_bytes = std::max<UINT64>(prebuild.UpdateScratchDataSizeInBytes, 256ull);
        auto scr_rd = MakeBufferDesc(parent_scr_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        ComPtr<ID3D12Resource> scratch;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &scr_rd,
                                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&scratch)))) return false;
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bdesc{};
        bdesc.SourceAccelerationStructureData = bit->second->GetGPUVirtualAddress();
        bdesc.DestAccelerationStructureData = bit->second->GetGPUVirtualAddress();
        bdesc.Inputs = inputs;
        bdesc.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();

        // Also refit any cached multi-section submesh BLASes for this mesh_id with strictly disjoint per-op scratch buffers
        struct SubRefitOp {
            ID3D12Resource* blas = nullptr;
            bool perform_update = true;
            D3D12_RAYTRACING_GEOMETRY_DESC gdesc{};
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
            ComPtr<ID3D12Resource> scratch;
        };
        std::vector<SubRefitOp> sub_ops;
        uint64_t total_scratch_bytes = parent_scr_bytes;
        for (auto& [skey, sblas] : rt_submesh_blas_cache_) {
            if (skey.mesh_id != mesh_id || !sblas || skey.index_count < 3u ||
                skey.first_index + skey.index_count > it->second.index_count) continue;
            auto suit = rt_submesh_blas_updatable_.find(skey);
            const bool can_update = (suit != rt_submesh_blas_updatable_.end() && suit->second);
            SubRefitOp op{};
            op.gdesc = gdesc;
            op.gdesc.Triangles.IndexBuffer = it->second.ib->GetGPUVirtualAddress() + static_cast<UINT64>(skey.first_index) * it->second.index_stride;
            op.gdesc.Triangles.IndexCount = skey.index_count;
            op.inputs = inputs;
            op.inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE |
                              D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO spb{};
            op.inputs.pGeometryDescs = &op.gdesc;
            dev5->GetRaytracingAccelerationStructurePrebuildInfo(&op.inputs, &spb);
            if (!can_update) {
                auto new_rd = MakeBufferDesc(std::max<UINT64>(spb.ResultDataMaxSizeInBytes, 256ull), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                ComPtr<ID3D12Resource> rebuilt;
                if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &new_rd,
                                                            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, nullptr, IID_PPV_ARGS(&rebuilt)))) {
                    return false;
                }
                sblas = std::move(rebuilt);
                rt_submesh_blas_updatable_[skey] = true;
                op.perform_update = false;
            } else {
                op.inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
                op.perform_update = true;
            }
            op.blas = sblas.Get();
            const UINT64 sub_scr_bytes = std::max<UINT64>(op.perform_update ? spb.UpdateScratchDataSizeInBytes : spb.ScratchDataSizeInBytes, 256ull);
            auto sscr_rd = MakeBufferDesc(sub_scr_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &sscr_rd,
                                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&op.scratch)))) {
                return false;
            }
            total_scratch_bytes += sub_scr_bytes;
            sub_ops.push_back(std::move(op));
        }

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        cl4->BuildRaytracingAccelerationStructure(&bdesc, 0, nullptr);
        std::vector<D3D12_RESOURCE_BARRIER> uav_bars;
        uav_bars.push_back(MakeUavBarrier(bit->second.Get()));
        for (auto& op : sub_ops) {
            op.inputs.pGeometryDescs = &op.gdesc;
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC sbdesc{};
            if (op.perform_update) sbdesc.SourceAccelerationStructureData = op.blas->GetGPUVirtualAddress();
            sbdesc.DestAccelerationStructureData = op.blas->GetGPUVirtualAddress();
            sbdesc.Inputs = op.inputs;
            sbdesc.ScratchAccelerationStructureData = op.scratch->GetGPUVirtualAddress();
            cl4->BuildRaytracingAccelerationStructure(&sbdesc, 0, nullptr);
            uav_bars.push_back(MakeUavBarrier(op.blas));
        }
        cmd_list_->ResourceBarrier(static_cast<UINT>(uav_bars.size()), uav_bars.data());
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        last_blas_refit_stats_.op_count = static_cast<uint32_t>(1u + sub_ops.size());
        last_blas_refit_stats_.batch_count = 1u;
        last_blas_refit_stats_.overlap_count = 0u;
        last_blas_refit_stats_.scratch_bytes = total_scratch_bytes;
        last_blas_refit_stats_.completed_cb_count++;
        return true;
    }

    void SetRayTracingSunAngularRadius(float tan_half_angle) override {
        rt_sun_tan_half_angle_ = std::clamp(tan_half_angle, 0.0f, 0.10f);
    }

    void SyncRestirLightsToSlot(uint32_t slot) {
        if (!initialized_ || !device_ || slot >= kMaxFramesInFlight) return;
        restir_lights_dirty_[slot] = false;
        if (restir_lights_cpu_.empty()) return;
        const uint32_t needed = std::max<uint32_t>(static_cast<uint32_t>(restir_lights_cpu_.size()), 16u);
        if (!restir_lights_buf_[slot] || needed > restir_lights_cap_[slot]) {
            const uint32_t cap = std::max<uint32_t>(needed, restir_lights_cap_[slot] * 2u);
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto rd = MakeBufferDesc(static_cast<UINT64>(cap) * sizeof(GpuClusteredLight));
            ComPtr<ID3D12Resource> nb;
            if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&nb)))) {
                return;
            }
            restir_lights_buf_[slot] = std::move(nb);
            restir_lights_cap_[slot] = cap;
        }
        void* p = nullptr;
        if (SUCCEEDED(restir_lights_buf_[slot]->Map(0, nullptr, &p)) && p) {
            std::memcpy(p, restir_lights_cpu_.data(), restir_lights_cpu_.size() * sizeof(GpuClusteredLight));
            restir_lights_buf_[slot]->Unmap(0, nullptr);
        }
    }

    void UploadRestirLightsInternal(const std::vector<GpuClusteredLight>& lights) {
        if (!initialized_ || !device_) return;
        restir_lights_cpu_ = lights;
        restir_light_count_ = static_cast<uint32_t>(lights.size());
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) restir_lights_dirty_[s] = true;
    }

    bool UploadRestirLights(const std::vector<GpuClusteredLight>& lights) override {
        restir_lights_explicit_ = true;
        UploadRestirLightsInternal(lights);
        return true;
    }

    struct PendingSubmeshBlasDX12 {
        ComPtr<ID3D12Resource> blas;
        UINT64 scratch_bytes = 256ull;
        D3D12_RAYTRACING_GEOMETRY_DESC gdesc{};
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
    };

    ID3D12Resource* GetOrQueueSubmeshBLAS(const Uuid7& mesh_id, uint32_t first_index, uint32_t index_count,
                                          ID3D12Device5* dev5, std::vector<PendingSubmeshBlasDX12>& pending,
                                          bool& out_used_submesh) {
        out_used_submesh = false;
        auto mit = mesh_cache_.find(mesh_id);
        if (mit == mesh_cache_.end() || !mit->second.vb || !mit->second.ib) return nullptr;
        if (first_index == 0u && (index_count == 0u || index_count >= mit->second.index_count)) {
            auto bit = rt_blas_cache_.find(mesh_id);
            if (bit != rt_blas_cache_.end() && bit->second) return bit->second.Get();
            // Self-heal if whole-mesh BLAS was previously evicted while only submeshes were active
            if (BuildRayTracingBLASInternal(mesh_id, mit->second.is_skinned_inst)) {
                auto bit2 = rt_blas_cache_.find(mesh_id);
                return (bit2 != rt_blas_cache_.end()) ? bit2->second.Get() : nullptr;
            }
            return nullptr;
        }
        const uint32_t icnt = (index_count > 0u && first_index + index_count <= mit->second.index_count)
            ? index_count : (mit->second.index_count - std::min(first_index, mit->second.index_count));
        if (icnt < 3u) return nullptr;
        out_used_submesh = true;
        RtSubmeshKeyDX12 key{mesh_id, first_index, icnt};
        auto sit = rt_submesh_blas_cache_.find(key);
        if (sit != rt_submesh_blas_cache_.end() && sit->second) return sit->second.Get();
        if (!dev5) return nullptr;

        const bool allow_update = mit->second.is_skinned_inst;
        PendingSubmeshBlasDX12 op{};
        op.gdesc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        op.gdesc.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        op.gdesc.Triangles.VertexBuffer.StartAddress = mit->second.vb->GetGPUVirtualAddress();
        op.gdesc.Triangles.VertexBuffer.StrideInBytes = sizeof(GpuVertex);
        op.gdesc.Triangles.VertexCount = mit->second.vertex_count;
        op.gdesc.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        op.gdesc.Triangles.IndexBuffer = mit->second.ib->GetGPUVirtualAddress() + static_cast<UINT64>(first_index) * mit->second.index_stride;
        op.gdesc.Triangles.IndexCount = icnt;
        op.gdesc.Triangles.IndexFormat = mit->second.index_format;
        op.inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        op.inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        op.inputs.NumDescs = 1;
        op.inputs.pGeometryDescs = &op.gdesc;
        op.inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE |
                          (allow_update ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                                        : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE);
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
        dev5->GetRaytracingAccelerationStructurePrebuildInfo(&op.inputs, &prebuild);
        if (prebuild.ResultDataMaxSizeInBytes == 0) return nullptr;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto res_rd = MakeBufferDesc(prebuild.ResultDataMaxSizeInBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &res_rd,
                                                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, nullptr, IID_PPV_ARGS(&op.blas)))) return nullptr;
        op.scratch_bytes = (std::max<UINT64>(prebuild.ScratchDataSizeInBytes, 256ull) + 255ull) & ~255ull;
        ID3D12Resource* raw = op.blas.Get();
        rt_submesh_blas_cache_[key] = op.blas;
        rt_submesh_blas_updatable_[key] = allow_update;
        pending.push_back(std::move(op));
        return raw;
    }

    void RefreshMeshBindlessSrvs(CachedDX12Mesh& cm) {
        if (!device_ || !srv_heap_ || cm.is_skinned_inst || !cm.vb || !cm.ib) return;
        // VB is bound as StructuredBuffer<GpuVertex> in SM 6.6 ResourceDescriptorHeap (must use Format=UNKNOWN + StructureByteStride!)
        if (cm.vb_srv_index != UINT_MAX) {
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Format = DXGI_FORMAT_UNKNOWN;
            sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            sd.Buffer.FirstElement = 0;
            sd.Buffer.NumElements = std::max(1u, cm.vertex_count);
            sd.Buffer.StructureByteStride = sizeof(GpuVertex);
            sd.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_NONE;
            D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            h.ptr += static_cast<SIZE_T>(cm.vb_srv_index) * srv_step_;
            device_->CreateShaderResourceView(cm.vb.Get(), &sd, h);
        }
        // IB is bound as raw ByteAddressBuffer in SM 6.6 ResourceDescriptorHeap (handles both 16-bit and 32-bit indices!)
        if (cm.ib_srv_index != UINT_MAX) {
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Format = DXGI_FORMAT_R32_TYPELESS;
            sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            sd.Buffer.FirstElement = 0;
            const UINT ib_dwords = static_cast<UINT>((static_cast<UINT64>(cm.index_stride) * cm.index_count + 3ull) / 4ull);
            sd.Buffer.NumElements = std::max(1u, ib_dwords);
            sd.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            h.ptr += static_cast<SIZE_T>(cm.ib_srv_index) * srv_step_;
            device_->CreateShaderResourceView(cm.ib.Get(), &sd, h);
        }
    }

    void EnsureMeshBindlessRawSrvs(CachedDX12Mesh& cm) {
        if (!device_ || !srv_heap_ || cm.is_skinned_inst || !cm.vb || !cm.ib) return;
        bool created = false;
        if (cm.vb_srv_index == UINT_MAX && next_srv_index_ < kSrvHeapCapacity) {
            cm.vb_srv_index = next_srv_index_++;
            created = true;
        }
        if (cm.ib_srv_index == UINT_MAX && next_srv_index_ < kSrvHeapCapacity) {
            cm.ib_srv_index = next_srv_index_++;
            created = true;
        }
        if (created) RefreshMeshBindlessSrvs(cm);
    }

    void ClearRayTracingTLAS() {
        WaitForGpu();
        rt_tlas_.Reset();
        rt_tlas_scratch_.Reset();
        rt_tlas_inst_buf_.Reset();
        rt_inst_meta_buf_.Reset();
        rt_inst_geom_buf_.Reset();
        rt_tlas_cap_ = 0u;
        rt_tlas_scratch_cap_ = 0u;
        rt_tlas_inst_cap_ = 0u;
        rt_inst_meta_cap_ = 0u;
        rt_inst_geom_cap_ = 0u;
        rt_tlas_has_masked_ = false;
    }

    bool BuildRayTracingTLAS(const std::vector<RtInstanceDesc>& instances) override {
        if (!SupportsRayTracingApi()) return false;
        if (instances.empty()) {
            // Issue #154: Empty instance list must actively clear stale TLAS state so ray queries cannot hit prior geometry.
            ClearRayTracingTLAS();
            return false;
        }
        FlushPendingDefaultUploads();
        // Issue #157: Wait for pipelined frames before overwriting shared TLAS/meta/geom GPU buffers
        WaitForGpu();
        ComPtr<ID3D12Device5> dev5;
        ComPtr<ID3D12GraphicsCommandList4> cl4;
        if (FAILED(device_.As(&dev5)) || FAILED(cmd_list_.As(&cl4))) return false;

        std::vector<D3D12_RAYTRACING_INSTANCE_DESC> descs;
        std::vector<GpuRtInstanceMetaData> metas;
        std::vector<GpuRtInstanceGeomDX12> geoms;
        std::vector<PendingSubmeshBlasDX12> pending_sub_blases;
        std::unordered_set<Uuid7> whole_mesh_blas_used;
        std::unordered_set<Uuid7> submesh_blas_used;
        descs.reserve(instances.size());
        metas.reserve(instances.size());
        geoms.reserve(instances.size());
        bool any_masked = false;
        for (const auto& inst : instances) {
            bool used_submesh = false;
            ID3D12Resource* blas_res = GetOrQueueSubmeshBLAS(inst.mesh_id, inst.first_index, inst.index_count,
                                                             dev5.Get(), pending_sub_blases, used_submesh);
            if (!blas_res) {
                auto bit = rt_blas_cache_.find(inst.mesh_id);
                if (bit == rt_blas_cache_.end() || !bit->second) continue;
                blas_res = bit->second.Get();
                used_submesh = false;
            }
            if (used_submesh) submesh_blas_used.insert(inst.mesh_id);
            else whole_mesh_blas_used.insert(inst.mesh_id);
            D3D12_RAYTRACING_INSTANCE_DESC id{};
            // Column-major GpuMat4 -> row-major 3x4 DXR Transform
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) {
                    id.Transform[r][c] = inst.transform.m[c * 4 + r];
                }
            }
            id.InstanceID = static_cast<UINT>(descs.size());
            id.InstanceMask = inst.mask ? inst.mask : 0xFFu;
            if ((id.InstanceMask & 0x02u) != 0u && id.InstanceMask != 0xFFu) any_masked = true;
            id.AccelerationStructure = blas_res->GetGPUVirtualAddress();
            descs.push_back(id);
            GpuRtInstanceMetaData md{};
            md.albedo_rough[0] = inst.albedo[0]; md.albedo_rough[1] = inst.albedo[1];
            md.albedo_rough[2] = inst.albedo[2]; md.albedo_rough[3] = inst.roughness;
            md.emissive_flags[0] = inst.emissive[0]; md.emissive_flags[1] = inst.emissive[1];
            md.emissive_flags[2] = inst.emissive[2]; md.emissive_flags[3] = 0.0f;
            metas.push_back(md);

            // Phase 1 Bindless Per-Texel RT Hit Shading descriptor (references resident VB/IB/Texture SRVs, zero duplication)
            GpuRtInstanceGeomDX12 gd{};
            gd.tint_scale[0] = inst.tint_color[0];
            gd.tint_scale[1] = inst.tint_color[1];
            gd.tint_scale[2] = inst.tint_color[2];
            const float sx = std::sqrt(inst.transform.m[0]*inst.transform.m[0] + inst.transform.m[1]*inst.transform.m[1] + inst.transform.m[2]*inst.transform.m[2]);
            const float sy = std::sqrt(inst.transform.m[4]*inst.transform.m[4] + inst.transform.m[5]*inst.transform.m[5] + inst.transform.m[6]*inst.transform.m[6]);
            const float sz = std::sqrt(inst.transform.m[8]*inst.transform.m[8] + inst.transform.m[9]*inst.transform.m[9] + inst.transform.m[10]*inst.transform.m[10]);
            gd.tint_scale[3] = std::max(0.01f, std::max(sx, std::max(sy, sz)));
            auto mit = mesh_cache_.find(inst.mesh_id);
            if (mit != mesh_cache_.end() && !mit->second.is_skinned_inst && mit->second.vb && mit->second.ib) {
                EnsureMeshBindlessRawSrvs(mit->second);
                if (mit->second.vb_srv_index != UINT_MAX && mit->second.ib_srv_index != UINT_MAX) {
                    gd.vb_srv_idx = mit->second.vb_srv_index;
                    gd.ib_srv_idx = mit->second.ib_srv_index;
                    gd.first_index = (inst.first_index < mit->second.index_count) ? inst.first_index : 0u;
                    const uint32_t icnt = (inst.index_count > 0u && gd.first_index + inst.index_count <= mit->second.index_count)
                        ? inst.index_count : (mit->second.index_count - gd.first_index);
                    gd.index_end = gd.first_index + icnt;
                    gd.vertex_count = mit->second.vertex_count;
                    gd.flags |= 8u; // valid_geom
                    if (mit->second.index_stride == 2u) gd.flags |= 2u; // use_16bit
                    if ((id.InstanceMask & 0x02u) != 0u) gd.flags |= 16u; // masked alpha-cutout foliage
                    if (inst.texture_id.IsValid()) {
                        auto tit = texture_cache_.find(inst.texture_id);
                        if (tit != texture_cache_.end()) {
                            gd.tex_srv_idx = tit->second.srv_index;
                            gd.flags |= 1u; // has_tex
                            // Issue #145 CRITICAL FIX: ONLY set is_hw_srgb (bit 2) when the GPU resource is ACTUALLY
                            // a hardware _SRGB format! Previously `|| inst.tex_is_srgb` skipped SRGBToLinear() on
                            // _UNORM albedo textures, lifting RT GI bounce & reflection brightness 2x-3x!
                            if (tit->second.is_hw_srgb) gd.flags |= 4u;
                        }
                    }
                }
            }
            geoms.push_back(gd);
        }
        if (descs.empty()) {
            // Issue #154: Non-empty request with 0 valid BLASes must also clear stale TLAS state.
            ClearRayTracingTLAS();
            return false;
        }

        // Build any newly queued submesh BLASes in bounded 32 MB scratch chunks (Issue #156: zero per-submesh scratch bloat!)
        if (!pending_sub_blases.empty()) {
            constexpr UINT64 kMaxSubChunkScratch = 32ull * 1024ull * 1024ull;
            size_t sidx = 0u;
            while (sidx < pending_sub_blases.size()) {
                size_t chunk_begin = sidx;
                UINT64 chunk_scratch = 0u;
                while (sidx < pending_sub_blases.size()) {
                    const UINT64 sb = pending_sub_blases[sidx].scratch_bytes;
                    if (sidx > chunk_begin && chunk_scratch + sb > kMaxSubChunkScratch) break;
                    chunk_scratch += sb;
                    ++sidx;
                }
                if (!EnsureDefaultUavScratchBuffer(rt_blas_scratch_, rt_blas_scratch_cap_, chunk_scratch)) break;
                cmd_alloc_->Reset();
                cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
                std::vector<D3D12_RESOURCE_BARRIER> sub_bars;
                sub_bars.reserve(sidx - chunk_begin);
                const D3D12_GPU_VIRTUAL_ADDRESS scr_base = rt_blas_scratch_->GetGPUVirtualAddress();
                UINT64 scr_off = 0u;
                for (size_t k = chunk_begin; k < sidx; ++k) {
                    auto& sb = pending_sub_blases[k];
                    sb.inputs.pGeometryDescs = &sb.gdesc;
                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC sbdesc{};
                    sbdesc.DestAccelerationStructureData = sb.blas->GetGPUVirtualAddress();
                    sbdesc.Inputs = sb.inputs;
                    sbdesc.ScratchAccelerationStructureData = scr_base + scr_off;
                    cl4->BuildRaytracingAccelerationStructure(&sbdesc, 0, nullptr);
                    sub_bars.push_back(MakeUavBarrier(sb.blas.Get()));
                    scr_off += sb.scratch_bytes;
                }
                cmd_list_->ResourceBarrier(static_cast<UINT>(sub_bars.size()), sub_bars.data());
                cmd_list_->Close();
                ID3D12CommandList* sub_lists[] = {cmd_list_.Get()};
                queue_->ExecuteCommandLists(1, sub_lists);
                WaitForGpu();
            }
            TrimRtScratchBuffers();
        }

        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        const UINT64 inst_bytes = sizeof(D3D12_RAYTRACING_INSTANCE_DESC) * descs.size();
        const UINT64 meta_bytes = sizeof(GpuRtInstanceMetaData) * metas.size();
        const UINT64 geom_bytes = sizeof(GpuRtInstanceGeomDX12) * geoms.size();
        auto ensureUploadBuf = [&](ComPtr<ID3D12Resource>& buf, UINT64& cap, UINT64 need) -> bool {
            if (buf && need <= cap) return true;
            const UINT64 new_cap = std::max<UINT64>(need, std::max<UINT64>(cap * 2ull, 4096ull));
            auto rd = MakeBufferDesc(new_cap);
            ComPtr<ID3D12Resource> nb;
            if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&nb)))) {
                return false;
            }
            buf = std::move(nb);
            cap = new_cap;
            return true;
        };
        if (!ensureUploadBuf(rt_tlas_inst_buf_, rt_tlas_inst_cap_, inst_bytes)) return false;
        void* p = nullptr;
        if (SUCCEEDED(rt_tlas_inst_buf_->Map(0, nullptr, &p)) && p) {
            std::memcpy(p, descs.data(), static_cast<size_t>(inst_bytes));
            rt_tlas_inst_buf_->Unmap(0, nullptr);
        }
        if (ensureUploadBuf(rt_inst_meta_buf_, rt_inst_meta_cap_, meta_bytes)) {
            if (SUCCEEDED(rt_inst_meta_buf_->Map(0, nullptr, &p)) && p) {
                std::memcpy(p, metas.data(), static_cast<size_t>(meta_bytes));
                rt_inst_meta_buf_->Unmap(0, nullptr);
            }
        }
        if (ensureUploadBuf(rt_inst_geom_buf_, rt_inst_geom_cap_, geom_bytes)) {
            if (SUCCEEDED(rt_inst_geom_buf_->Map(0, nullptr, &p)) && p) {
                std::memcpy(p, geoms.data(), static_cast<size_t>(geom_bytes));
                rt_inst_geom_buf_->Unmap(0, nullptr);
            }
        }

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
        inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        inputs.NumDescs = static_cast<UINT>(descs.size());
        inputs.InstanceDescs = rt_tlas_inst_buf_->GetGPUVirtualAddress();
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;

        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
        dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);
        if (prebuild.ResultDataMaxSizeInBytes == 0) return false;

        if (!rt_tlas_ || prebuild.ResultDataMaxSizeInBytes > rt_tlas_cap_) {
            const UINT64 new_cap = std::max<UINT64>(prebuild.ResultDataMaxSizeInBytes, rt_tlas_cap_ * 2ull);
            auto res_rd = MakeBufferDesc(new_cap, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            ComPtr<ID3D12Resource> new_tlas;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &res_rd,
                                                        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, nullptr, IID_PPV_ARGS(&new_tlas)))) return false;
            rt_tlas_ = std::move(new_tlas);
            rt_tlas_cap_ = new_cap;
        }
        if (!EnsureDefaultUavScratchBuffer(rt_tlas_scratch_, rt_tlas_scratch_cap_, prebuild.ScratchDataSizeInBytes)) return false;

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bdesc{};
        bdesc.DestAccelerationStructureData = rt_tlas_->GetGPUVirtualAddress();
        bdesc.Inputs = inputs;
        bdesc.ScratchAccelerationStructureData = rt_tlas_scratch_->GetGPUVirtualAddress();

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        cl4->BuildRaytracingAccelerationStructure(&bdesc, 0, nullptr);
        D3D12_RESOURCE_BARRIER uav_b = MakeUavBarrier(rt_tlas_.Get());
        cmd_list_->ResourceBarrier(1, &uav_b);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        TrimRtScratchBuffers();

        // Issue #156: Evict superseded whole-mesh BLASes for multi-material meshes that only instantiate submeshes
        for (const Uuid7& mid : submesh_blas_used) {
            if (whole_mesh_blas_used.find(mid) == whole_mesh_blas_used.end()) {
                rt_blas_cache_.erase(mid);
                rt_blas_updatable_.erase(mid);
            }
        }
        rt_tlas_has_masked_ = any_masked;
        return true;
    }

    bool HasRayTracingTLAS() const override { return rt_tlas_ != nullptr; }

    // ---- Indirect GPU Frustum Cull ----
    bool SupportsIndirectDraw() const override { return initialized_ && device_ != nullptr && !hlsl_source_.empty(); }

    bool ExecuteIndirectCullAndCount(const GpuFrameConstants& frame,
                                     const std::vector<GpuIndirectDrawRecord>& records,
                                     uint32_t& out_visible_count) override {
        out_visible_count = 0;
        if (!initialized_ || records.empty()) return false;
        EnsureIndirectCullPipeline();
        if (!indirect_cull_pso_) return false;
        const uint32_t count = static_cast<uint32_t>(records.size());
        const float* m = frame.view_proj.m;
        IndirectCullCBData cb_data{};
        auto setPlane = [&](int p, float a, float b, float c, float d) {
            float l = std::sqrt(a * a + b * b + c * c);
            if (l > 1e-6f) { cb_data.planes[p][0] = a / l; cb_data.planes[p][1] = b / l; cb_data.planes[p][2] = c / l; cb_data.planes[p][3] = d / l; }
        };
        setPlane(0, m[3] + m[0], m[7] + m[4], m[11] + m[8],  m[15] + m[12]);
        setPlane(1, m[3] - m[0], m[7] - m[4], m[11] - m[8],  m[15] - m[12]);
        setPlane(2, m[3] + m[1], m[7] + m[5], m[11] + m[9],  m[15] + m[13]);
        setPlane(3, m[3] - m[1], m[7] - m[5], m[11] - m[9],  m[15] - m[13]);
        setPlane(4, m[2],        m[6],        m[10],         m[14]);
        setPlane(5, m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);
        cb_data.counts[0] = count;

        std::vector<GpuIndirectRecordData> packed(count);
        for (uint32_t i = 0; i < count; ++i) {
            packed[i].model = records[i].model;
            std::memcpy(packed[i].bound_center_radius, records[i].bound_center_radius, 16);
            packed[i].cmd_info[0] = records[i].first_index;
            packed[i].cmd_info[1] = records[i].index_count;
            packed[i].cmd_info[2] = records[i].base_vertex;
            packed[i].cmd_info[3] = records[i].mesh_slot;
        }

        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
        ComPtr<ID3D12Resource> cb, rec_buf, flags_buf, cnt_zero, cnt_buf, cnt_rb;
        auto cbrd = MakeBufferDesc(256u);
        auto rrd = MakeBufferDesc(sizeof(GpuIndirectRecordData) * count);
        auto frd = MakeBufferDesc(sizeof(uint32_t) * count, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto crd = MakeBufferDesc(16u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto crd_up = MakeBufferDesc(16u);
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &cbrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cb))) ||
            FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&rec_buf))) ||
            FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &frd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&flags_buf))) ||
            FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &crd_up, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cnt_zero))) ||
            FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &crd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&cnt_buf))) ||
            FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &crd_up, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&cnt_rb)))) {
            return false;
        }
        void* mp = nullptr;
        cb->Map(0, nullptr, &mp); std::memcpy(mp, &cb_data, sizeof(cb_data)); cb->Unmap(0, nullptr);
        rec_buf->Map(0, nullptr, &mp); std::memcpy(mp, packed.data(), sizeof(GpuIndirectRecordData) * count); rec_buf->Unmap(0, nullptr);
        cnt_zero->Map(0, nullptr, &mp); std::memset(mp, 0, 16u); cnt_zero->Unmap(0, nullptr);

        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), indirect_cull_pso_.Get());
        cmd_list_->CopyBufferRegion(cnt_buf.Get(), 0, cnt_zero.Get(), 0, 16u);
        auto toUav = MakeTransition(cnt_buf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd_list_->ResourceBarrier(1, &toUav);
        cmd_list_->SetComputeRootSignature(indirect_cull_rs_.Get());
        cmd_list_->SetComputeRootConstantBufferView(0, cb->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootShaderResourceView(1, rec_buf->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootUnorderedAccessView(2, flags_buf->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootUnorderedAccessView(3, cnt_buf->GetGPUVirtualAddress());
        cmd_list_->Dispatch((count + 63u) / 64u, 1, 1);
        auto toSrc = MakeTransition(cnt_buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd_list_->ResourceBarrier(1, &toSrc);
        cmd_list_->CopyBufferRegion(cnt_rb.Get(), 0, cnt_buf.Get(), 0, 16u);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        uint32_t* cp = nullptr;
        if (FAILED(cnt_rb->Map(0, nullptr, reinterpret_cast<void**>(&cp)))) return false;
        out_visible_count = cp[0];
        cnt_rb->Unmap(0, nullptr);
        last_indirect_stats_.indirect_submitted = count;
        last_indirect_stats_.indirect_visible = out_visible_count;
        last_indirect_stats_.indirect_culled = count - std::min(count, out_visible_count);
        return true;
    }

    GpuIndirectStats LastGpuDrivenStats() const override { return last_indirect_stats_; }

    std::vector<GpuMemoryEntry> GetGpuMemoryBreakdown() const override {
        std::vector<GpuMemoryEntry> out;
        for (const auto& [id, m] : mesh_cache_) {
            out.push_back({id, "StaticMesh", m.gpu_bytes ? m.gpu_bytes : (static_cast<uint64_t>(m.vertex_count) * sizeof(GpuVertex) + static_cast<uint64_t>(m.index_count) * m.index_stride)});
        }
        for (const auto& [id, s] : skinned_assets_) {
            out.push_back({id, "SkeletalAsset", s.gpu_bytes ? s.gpu_bytes : (static_cast<uint64_t>(s.vertex_count) * sizeof(GpuSkinVertex))});
        }
        for (const auto& [id, t] : texture_cache_) {
            out.push_back({id, "Texture", t.gpu_bytes ? t.gpu_bytes : (static_cast<uint64_t>(t.w) * static_cast<uint64_t>(t.h) * 4ULL)});
        }
        for (const auto& [id, b] : rt_blas_cache_) {
            (void)b;
            out.push_back({id, "RayTracingBLAS", 65536ULL});
        }
        if (rt_tlas_) out.push_back({Uuid7{}, "RayTracingTLAS", 65536ULL});
        out.push_back({Uuid7{}, "RenderTargets", static_cast<uint64_t>(width_) * static_cast<uint64_t>(height_) * 16ULL});
        return out;
    }

    bool UpdateDynamicGIProbes(const GpuFrameConstants& frame,
                               const FVector& bounds_min,
                               const FVector& bounds_max,
                               int nx, int ny, int nz,
                               std::vector<FVioSHIrradiance>* out_probes) override {
        if (!initialized_ || nx <= 0 || ny <= 0 || nz <= 0) return false;
        FlushPendingDefaultUploads();
        WaitForGpu();
        std::vector<FVioSHIrradiance> probes;
        if (global_sdf_tex_ && frame_cb_[0]) {
            EnsureProbeShTextures(nx, ny, nz);
            EnsureSdfGiPipeline();
        }
        if (sdf_gi_rs_ && sdf_gi_pso_ && sdf_gi_cb_[0] && global_sdf_tex_ && frame_cb_[0] &&
            probe_sh_tex_[0] && probe_sh_tex_[1] && probe_sh_tex_[2] && probe_sh_tex_[3]) {
            const uint32_t total = static_cast<uint32_t>(nx) * static_cast<uint32_t>(ny) * static_cast<uint32_t>(nz);
            const bool want_cpu_readback = (out_probes != nullptr);
            const UINT64 bytes = want_cpu_readback ? (static_cast<UINT64>(total) * 4u * 16u) : 64u;
            auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
            auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
            ComPtr<ID3D12Resource> out_buf, rb_buf;
            auto ord = MakeBufferDesc(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            auto rrd = MakeBufferDesc(bytes);
            const bool out_ok = SUCCEEDED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ord,
                                                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                                           IID_PPV_ARGS(&out_buf)));
            const bool rb_ok = !want_cpu_readback ||
                               SUCCEEDED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rrd,
                                                                          D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                                          IID_PPV_ARGS(&rb_buf)));
            if (out_ok && rb_ok) {
                void* p = nullptr;
                if (SUCCEEDED(frame_cb_[0]->Map(0, nullptr, &p)) && p) {
                    std::memcpy(p, &frame, sizeof(frame));
                    frame_cb_[0]->Unmap(0, nullptr);
                }
                const FVector sbmin = has_global_sdf_ ? cached_sdf_.BoundsMin() : bounds_min;
                const FVector sbmax = has_global_sdf_ ? cached_sdf_.BoundsMax() : bounds_max;
                SdfGiCBData scb{};
                scb.bmin[0] = static_cast<float>(sbmin.X); scb.bmin[1] = static_cast<float>(sbmin.Y); scb.bmin[2] = static_cast<float>(sbmin.Z);
                scb.bmin[3] = has_global_sdf_ ? 1.0f : 0.0f;
                scb.bmax[0] = static_cast<float>(sbmax.X); scb.bmax[1] = static_cast<float>(sbmax.Y); scb.bmax[2] = static_cast<float>(sbmax.Z);
                scb.bmax[3] = want_cpu_readback ? 1.0f : 0.0f;
                scb.probe_bmin[0] = static_cast<float>(bounds_min.X); scb.probe_bmin[1] = static_cast<float>(bounds_min.Y); scb.probe_bmin[2] = static_cast<float>(bounds_min.Z);
                scb.probe_bmax[0] = static_cast<float>(bounds_max.X); scb.probe_bmax[1] = static_cast<float>(bounds_max.Y); scb.probe_bmax[2] = static_cast<float>(bounds_max.Z);
                scb.dims[0] = static_cast<uint32_t>(nx); scb.dims[1] = static_cast<uint32_t>(ny); scb.dims[2] = static_cast<uint32_t>(nz); scb.dims[3] = total;
                sdf_gi_cb_cpu_ = scb;
                for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) sdf_gi_cb_dirty_[s] = true;
                if (SUCCEEDED(sdf_gi_cb_[0]->Map(0, nullptr, &p)) && p) {
                    std::memcpy(p, &scb, sizeof(scb));
                    sdf_gi_cb_[0]->Unmap(0, nullptr);
                }

                constexpr D3D12_RESOURCE_STATES kProbeSrvState =
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                cmd_alloc_->Reset();
                cmd_list_->Reset(cmd_alloc_.Get(), sdf_gi_pso_.Get());
                ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get()};
                cmd_list_->SetDescriptorHeaps(1, heaps);
                D3D12_RESOURCE_BARRIER pToUav[4]{};
                for (int k = 0; k < 4; ++k) {
                    pToUav[k] = MakeTransition(probe_sh_tex_[k].Get(), kProbeSrvState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                }
                cmd_list_->ResourceBarrier(4, pToUav);

                cmd_list_->SetComputeRootSignature(sdf_gi_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, frame_cb_[0]->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootConstantBufferView(1, sdf_gi_cb_[0]->GetGPUVirtualAddress());
                D3D12_GPU_DESCRIPTOR_HANDLE gh = srv_heap_->GetGPUDescriptorHandleForHeapStart();
                gh.ptr += static_cast<SIZE_T>(global_sdf_srv_index_) * srv_step_;
                cmd_list_->SetComputeRootDescriptorTable(2, gh);
                cmd_list_->SetComputeRootUnorderedAccessView(3, out_buf->GetGPUVirtualAddress());
                D3D12_GPU_DESCRIPTOR_HANDLE puh = srv_heap_->GetGPUDescriptorHandleForHeapStart();
                puh.ptr += static_cast<SIZE_T>(probe_sh_uav_base_) * srv_step_;
                cmd_list_->SetComputeRootDescriptorTable(4, puh);
                cmd_list_->Dispatch((total + 63u) / 64u, 1u, 1u);

                D3D12_RESOURCE_BARRIER pToSrv[5]{};
                for (int k = 0; k < 4; ++k) {
                    pToSrv[k] = MakeTransition(probe_sh_tex_[k].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kProbeSrvState);
                }
                UINT bar_cnt = 4u;
                if (want_cpu_readback) {
                    pToSrv[bar_cnt++] = MakeTransition(out_buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                }
                cmd_list_->ResourceBarrier(bar_cnt, pToSrv);
                if (want_cpu_readback) {
                    cmd_list_->CopyResource(rb_buf.Get(), out_buf.Get());
                }
                cmd_list_->Close();
                ID3D12CommandList* lists[] = {cmd_list_.Get()};
                queue_->ExecuteCommandLists(1, lists);
                WaitForGpu();

                // Issue #145/#146: Direct GPU probe_sh_tex_[0..3] UAV output (exact Metal 3 parity, zero CPU roundtrip!)
                surface_cache_bmin_ = bounds_min;
                surface_cache_bmax_ = bounds_max;
                surface_cache_dims_[0] = nx; surface_cache_dims_[1] = ny; surface_cache_dims_[2] = nz;
                surface_cache_sky_occ_ = 0.85f;
                surface_cache_enabled_ = true;
                surface_cache_cb_cpu_ = SurfaceCacheCBData{};
                surface_cache_cb_cpu_.bmin[0] = static_cast<float>(bounds_min.X);
                surface_cache_cb_cpu_.bmin[1] = static_cast<float>(bounds_min.Y);
                surface_cache_cb_cpu_.bmin[2] = static_cast<float>(bounds_min.Z);
                surface_cache_cb_cpu_.bmin[3] = 1.0f;
                surface_cache_cb_cpu_.bmax[0] = static_cast<float>(bounds_max.X);
                surface_cache_cb_cpu_.bmax[1] = static_cast<float>(bounds_max.Y);
                surface_cache_cb_cpu_.bmax[2] = static_cast<float>(bounds_max.Z);
                surface_cache_cb_cpu_.bmax[3] = 0.85f;
                surface_cache_cb_cpu_.dims[0] = static_cast<uint32_t>(nx);
                surface_cache_cb_cpu_.dims[1] = static_cast<uint32_t>(ny);
                surface_cache_cb_cpu_.dims[2] = static_cast<uint32_t>(nz);
                for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) surface_cache_cb_dirty_[s] = true;

                if (want_cpu_readback && SUCCEEDED(rb_buf->Map(0, nullptr, &p)) && p) {
                    probes.resize(total);
                    std::memcpy(probes.data(), p, static_cast<size_t>(bytes));
                    rb_buf->Unmap(0, nullptr);
                    *out_probes = std::move(probes);
                }
                return true;
            }
        }
        if (has_global_sdf_ && CudaTraceSdfGIProbes(cached_sdf_, frame, bounds_min, bounds_max, nx, ny, nz, probes)) {
            UploadSurfaceCacheProbes(bounds_min, bounds_max, nx, ny, nz, probes, 0.85f);
            if (out_probes) *out_probes = std::move(probes);
            return true;
        }
        CpuReferenceTraceSdfGIProbes(cached_sdf_, frame, bounds_min, bounds_max, nx, ny, nz, probes);
        UploadSurfaceCacheProbes(bounds_min, bounds_max, nx, ny, nz, probes, 0.85f);
        if (out_probes) *out_probes = std::move(probes);
        return true;
    }

    bool SupportsMeshShaders() const override {
        if (!initialized_ || !device_) return false;
        D3D12_FEATURE_DATA_D3D12_OPTIONS7 opts7{};
        if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &opts7, sizeof(opts7)))) {
            return opts7.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
        }
        return false;
    }

    bool HasMeshletMesh(const Uuid7& mesh_id) const override {
        return meshlet_cache_.find(mesh_id) != meshlet_cache_.end();
    }

    bool UploadMeshletMesh(const Uuid7& mesh_id, const FVioMeshletMesh& mm) override {
        if (!initialized_ || !mesh_id.IsValid() || mm.meshlets.empty() || mm.lod_positions.empty()) return false;
        if (meshlet_cache_.find(mesh_id) != meshlet_cache_.end()) {
            FlushPendingDefaultUploads();
            WaitForGpu();
        }
        CachedDX12Meshlet cm;
        cm.cpu = mm;
        // Issue #156/#146: Defer VisBuf CPU float4 vertex & u32 triangle unpacking until EnsureVisBufMeshInPool()
        // so non-VisBuf scenes save tens of MB of RAM and startup CPU work!
        std::vector<GpuVertex> verts(mm.lod_positions.size());
        for (size_t i = 0; i < mm.lod_positions.size(); ++i) {
            const auto& p = mm.lod_positions[i];
            const auto n = (i < mm.lod_normals.size()) ? mm.lod_normals[i] : FVector3f(0.f, 0.f, 1.f);
            const auto uv = (i < mm.lod_uvs.size()) ? mm.lod_uvs[i] : FVector2f(0.f, 0.f);
            const auto c = (i < mm.lod_colors.size()) ? mm.lod_colors[i] : FColor(255, 255, 255, 255);
            auto& v = verts[i];
            v.pos[0] = p.X; v.pos[1] = p.Y; v.pos[2] = p.Z;
            v.u = uv.X; v.v = uv.Y;
            v.normal[0] = PackSNorm16(n.X);
            v.normal[1] = PackSNorm16(n.Y);
            v.normal[2] = PackSNorm16(n.Z);
            v.normal[3] = 0;
            v.color[0] = c.R; v.color[1] = c.G; v.color[2] = c.B; v.color[3] = c.A;
        }
        // Upload GPU-resident meshlet buffers directly to VRAM (DEFAULT heap) via batched staging copy
        if (device_) {
            std::vector<GpuMeshletDX12> gms(mm.meshlets.size());
            for (size_t i = 0; i < mm.meshlets.size(); ++i) {
                const auto& m = mm.meshlets[i];
                auto& g = gms[i];
                g.vertex_offset = m.vertex_offset; g.vertex_count = m.vertex_count;
                g.triangle_offset = m.triangle_offset; g.triangle_count = m.triangle_count;
                std::memcpy(g.bound_center, m.bound_center, 12); g.bound_radius = m.bound_radius;
                std::memcpy(g.cone_axis, m.cone_axis, 12); g.cone_cutoff = m.cone_cutoff;
                g.lod_error = m.lod_error; g.parent_error = m.parent_error;
                g.lod_mat_packed = m.lod_level; g.group_id = m.group_id;
            }
            std::vector<uint8_t> tidx_pad(mm.meshlet_triangles.begin(), mm.meshlet_triangles.end());
            while (tidx_pad.size() < 8u || (tidx_pad.size() & 3u) != 0u) tidx_pad.push_back(0u);
            constexpr D3D12_RESOURCE_STATES kMlSrvState =
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            const BufferUploadItemDX12 uploads[4] = {
                {gms.data(), gms.size() * sizeof(GpuMeshletDX12), std::addressof(cm.meshlets_buf), kMlSrvState},
                {verts.data(), verts.size() * sizeof(GpuVertex), std::addressof(cm.vbuf), kMlSrvState},
                {mm.meshlet_vertices.data(), mm.meshlet_vertices.size() * sizeof(uint32_t), std::addressof(cm.vidx_buf), kMlSrvState},
                {tidx_pad.data(), tidx_pad.size(), std::addressof(cm.tidx_buf), kMlSrvState},
            };
            QueueDefaultBufferUpload(uploads, 4u);
            // Issue #156: Skip unused vis_buf UAV on HW mesh shader GPUs (amplification shader culls on-chip!)
            if (!SupportsMeshShaders()) {
                auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
                auto vrd = MakeBufferDesc(std::max<UINT64>(mm.meshlets.size() * sizeof(uint32_t), 16u), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &vrd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&cm.vis_buf));
            }
        }
        meshlet_cache_[mesh_id] = std::move(cm);
        return true;
    }

    void EnsureStaticMeshFromMeshlet(const Uuid7& mesh_id, const FVioMeshletMesh& mm) {
        if (mesh_cache_.find(mesh_id) != mesh_cache_.end() || mm.lod_positions.empty()) return;
        std::vector<GpuVertex> verts(mm.lod_positions.size());
        for (size_t i = 0; i < mm.lod_positions.size(); ++i) {
            const auto& p = mm.lod_positions[i];
            const auto n = (i < mm.lod_normals.size()) ? mm.lod_normals[i] : FVector3f(0.f, 0.f, 1.f);
            const auto uv = (i < mm.lod_uvs.size()) ? mm.lod_uvs[i] : FVector2f(0.f, 0.f);
            const auto c = (i < mm.lod_colors.size()) ? mm.lod_colors[i] : FColor(255, 255, 255, 255);
            auto& v = verts[i];
            v.pos[0] = p.X; v.pos[1] = p.Y; v.pos[2] = p.Z;
            v.u = uv.X; v.v = uv.Y;
            v.normal[0] = PackSNorm16(n.X);
            v.normal[1] = PackSNorm16(n.Y);
            v.normal[2] = PackSNorm16(n.Z);
            v.normal[3] = 0;
            v.color[0] = c.R; v.color[1] = c.G; v.color[2] = c.B; v.color[3] = c.A;
        }
        bool has_lod0 = false;
        for (const auto& ml : mm.meshlets) {
            if (ml.lod_level == 0u) { has_lod0 = true; break; }
        }
        std::vector<uint32_t> indices;
        for (const auto& ml : mm.meshlets) {
            if (has_lod0 && ml.lod_level != 0u) continue;
            for (uint32_t t = 0; t < ml.triangle_count; ++t) {
                const size_t toff = static_cast<size_t>(ml.triangle_offset) + static_cast<size_t>(t) * 3u;
                if (toff + 2u >= mm.meshlet_triangles.size()) break;
                const size_t mv0 = static_cast<size_t>(ml.vertex_offset) + mm.meshlet_triangles[toff + 0u];
                const size_t mv1 = static_cast<size_t>(ml.vertex_offset) + mm.meshlet_triangles[toff + 1u];
                const size_t mv2 = static_cast<size_t>(ml.vertex_offset) + mm.meshlet_triangles[toff + 2u];
                if (mv0 >= mm.meshlet_vertices.size() || mv1 >= mm.meshlet_vertices.size() || mv2 >= mm.meshlet_vertices.size()) continue;
                const uint32_t i0 = mm.meshlet_vertices[mv0];
                const uint32_t i1 = mm.meshlet_vertices[mv1];
                const uint32_t i2 = mm.meshlet_vertices[mv2];
                if (i0 < verts.size() && i1 < verts.size() && i2 < verts.size()) {
                    indices.push_back(i0);
                    indices.push_back(i1);
                    indices.push_back(i2);
                }
            }
        }
        if (!verts.empty() && indices.size() >= 3u) {
            UploadStaticMesh(mesh_id, verts.data(), static_cast<uint32_t>(verts.size()),
                             indices.data(), static_cast<uint32_t>(indices.size()), 1u);
        }
    }

    bool SimulateGpuParticles(const GpuParticleSimParams& params,
                              std::vector<GpuParticleState>& io_particles) override {
        if (!initialized_) return false;
        if (CudaSimulateParticles(params, io_particles)) return true;
        if (!io_particles.empty()) EnsureParticlePipelines();
        if (particle_sim_pso_ && !io_particles.empty()) {
            const uint32_t cnt = static_cast<uint32_t>(io_particles.size());
            const UINT64 bytes = sizeof(GpuParticleState) * cnt;
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
            auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
            ComPtr<ID3D12Resource> cb, up, gpu, rb;
            auto cbrd = MakeBufferDesc(256u);
            auto brd = MakeBufferDesc(bytes);
            auto grd = MakeBufferDesc(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &cbrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cb))) &&
                SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &brd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up))) &&
                SUCCEEDED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &grd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&gpu))) &&
                SUCCEEDED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &brd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))) {
                GpuParticleSimParams pc = params;
                pc.count = cnt;
                void* mp = nullptr;
                cb->Map(0, nullptr, &mp); std::memcpy(mp, &pc, sizeof(pc)); cb->Unmap(0, nullptr);
                up->Map(0, nullptr, &mp); std::memcpy(mp, io_particles.data(), static_cast<size_t>(bytes)); up->Unmap(0, nullptr);
                cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), particle_sim_pso_.Get());
                cmd_list_->CopyBufferRegion(gpu.Get(), 0, up.Get(), 0, bytes);
                auto toUav = MakeTransition(gpu.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &toUav);
                cmd_list_->SetComputeRootSignature(particle_sim_rs_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, cb->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(1, gpu->GetGPUVirtualAddress());
                cmd_list_->Dispatch((cnt + 63u) / 64u, 1, 1);
                auto toSrc = MakeTransition(gpu.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd_list_->ResourceBarrier(1, &toSrc);
                cmd_list_->CopyBufferRegion(rb.Get(), 0, gpu.Get(), 0, bytes);
                cmd_list_->Close();
                ID3D12CommandList* lists[] = {cmd_list_.Get()};
                queue_->ExecuteCommandLists(1, lists);
                WaitForGpu();
                if (SUCCEEDED(rb->Map(0, nullptr, &mp))) {
                    std::memcpy(io_particles.data(), mp, static_cast<size_t>(bytes));
                    rb->Unmap(0, nullptr);
                    gpu_particles_buf_ = std::move(gpu);
                    gpu_particle_count_ = cnt;
                    return true;
                }
            }
        }
        CpuReferenceParticleSim(params, io_particles);
        return true;
    }

    // ---- Issue #155: Bounded DX12 Readback Staging Ring + Timed Readback + Fast Zlib PNG ----
    bool SupportsAsyncFrameCapture() const override {
        return initialized_ && device_ && queue_ && fence_ && offscreen_color_;
    }

    bool ArmAsyncFrameCapture(uint64_t handle, uint64_t frame_id, uint64_t tick_id, uint32_t max_ring_slots) override {
        if (!initialized_ || !device_ || handle == 0u) return false;
        const uint32_t cap = std::clamp<uint32_t>(max_ring_slots, 1u, 16u);
        if (armed_capture_slot_idx_ >= 0) return false;

        uint32_t active_cnt = 0u;
        int free_idx = -1;
        for (size_t i = 0; i < async_capture_slots_.size(); ++i) {
            const auto& s = async_capture_slots_[i];
            if (s.in_use) {
                if (s.handle == handle) return false;
                ++active_cnt;
            } else if (free_idx < 0) {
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
        s.fence_val = 0u;
        armed_capture_slot_idx_ = free_idx;
        return true;
    }

    bool IsAsyncCaptureReady(uint64_t handle) const override {
        if (handle == 0u) return false;
        for (const auto& s : async_capture_slots_) {
            if (!s.in_use || s.handle != handle) continue;
            if (s.failed) return true;
            if (!s.submitted || !fence_) return false;
            return fence_->GetCompletedValue() >= s.fence_val;
        }
        return false;
    }

    bool ResolveAsyncFrameCapture(uint64_t handle, bool wait_if_pending, GpuAsyncCaptureReadback& out) override {
        out = GpuAsyncCaptureReadback{};
        out.handle = handle;
        if (handle == 0u) return false;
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
                s.fence_val = 0u;
            };

            if (s.failed) {
                releaseSlot();
                return false;
            }
            if (!s.submitted || !fence_) return false;

            if (fence_->GetCompletedValue() < s.fence_val) {
                if (!wait_if_pending) return false;
                const double tw0 = FPlatformTime::Seconds();
                if (fence_event_) {
                    fence_->SetEventOnCompletion(s.fence_val, fence_event_);
                    WaitForSingleObject(fence_event_, INFINITE);
                } else {
                    WaitForGpu();
                }
                out.wait_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
            }

            if (!s.staging_buf || s.width <= 0 || s.height <= 0) {
                releaseSlot();
                return false;
            }

            const double tr0 = FPlatformTime::Seconds();
            const UINT64 map_bytes = (s.copy_bytes > 0u && s.copy_bytes <= s.buf_bytes) ? s.copy_bytes : s.buf_bytes;
            D3D12_RANGE read_range{0u, static_cast<SIZE_T>(map_bytes)};
            uint8_t* mapped = nullptr;
            if (FAILED(s.staging_buf->Map(0u, &read_range, reinterpret_cast<void**>(&mapped))) || !mapped) {
                releaseSlot();
                return false;
            }
            const size_t dst_stride = static_cast<size_t>(s.width) * 4u;
            out.rgba8.resize(dst_stride * static_cast<size_t>(s.height));
            ConvertBgraToRgbaRows(mapped, static_cast<size_t>(s.footprint.Footprint.RowPitch),
                                  out.rgba8.data(), dst_stride, s.width, s.height);
            D3D12_RANGE written_range{0u, 0u};
            s.staging_buf->Unmap(0u, &written_range);
            out.readback_ms = (FPlatformTime::Seconds() - tr0) * 1000.0;
            out.width = s.width;
            out.height = s.height;
            out.ok = true;
            releaseSlot();
            return true;
        }
        return false;
    }

    void DiscardAsyncFrameCapture(uint64_t handle) override {
        if (handle == 0u) return;
        for (size_t i = 0; i < async_capture_slots_.size(); ++i) {
            auto& s = async_capture_slots_[i];
            if (!s.in_use || s.handle != handle) continue;
            if (s.submitted && fence_ && fence_->GetCompletedValue() < s.fence_val) {
                if (fence_event_) {
                    fence_->SetEventOnCompletion(s.fence_val, fence_event_);
                    WaitForSingleObject(fence_event_, INFINITE);
                } else {
                    WaitForGpu();
                }
            }
            if (armed_capture_slot_idx_ == static_cast<int>(i)) armed_capture_slot_idx_ = -1;
            s.in_use = false;
            s.armed = false;
            s.submitted = false;
            s.failed = false;
            s.handle = 0u;
            s.fence_val = 0u;
            return;
        }
    }

    void DiscardAllAsyncFrameCaptures() override {
        for (auto& s : async_capture_slots_) {
            if (s.submitted && fence_ && fence_->GetCompletedValue() < s.fence_val) {
                WaitForGpu();
            }
            if (s.buf_bytes > 0u && allocated_gpu_bytes_ >= s.buf_bytes) {
                allocated_gpu_bytes_ -= s.buf_bytes;
            }
            s.staging_buf.Reset();
            s.buf_bytes = 0u;
        }
        async_capture_slots_.clear();
        armed_capture_slot_idx_ = -1;
    }

    // ---- Readbacks: Color, Velocity RG16F, Semantic Actor Pick R32U, 2x2 G-Buffer Contact Sheet ----
    // Issue #156/#157: Lazy readback buffer allocation + explicit WaitForGpu() drain before sync readback
    bool ReadbackColorRGBA8Timed(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h,
                                 double& out_wait_ms, double& out_readback_ms) override {
        out_wait_ms = 0.0;
        out_readback_ms = 0.0;
        if (!initialized_ || !offscreen_color_ || !device_) return false;
        out_w = width_; out_h = height_;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
        UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
        auto desc = offscreen_color_->GetDesc();
        device_->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, &num_rows, &row_bytes, &total_bytes);
        if (total_bytes == 0u) return false;
        if (!readback_buf_ || readback_buf_->GetDesc().Width < total_bytes) {
            auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
            auto rb_rd = MakeBufferDesc(total_bytes);
            if (FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_rd,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                        IID_PPV_ARGS(&readback_buf_))) || !readback_buf_) {
                return false;
            }
        }

        const double tw0 = FPlatformTime::Seconds();
        WaitForGpu();
        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        D3D12_TEXTURE_COPY_LOCATION src{offscreen_color_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION dst{readback_buf_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        dst.PlacedFootprint = footprint;
        cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        out_wait_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;

        const double tr0 = FPlatformTime::Seconds();
        D3D12_RANGE read_range{0u, static_cast<SIZE_T>(total_bytes)};
        uint8_t* mapped = nullptr;
        if (FAILED(readback_buf_->Map(0, &read_range, reinterpret_cast<void**>(&mapped))) || !mapped) return false;
        const size_t dst_stride = static_cast<size_t>(width_) * 4u;
        out_rgba8.resize(dst_stride * static_cast<size_t>(height_));
        ConvertBgraToRgbaRows(mapped, static_cast<size_t>(footprint.Footprint.RowPitch),
                              out_rgba8.data(), dst_stride, width_, height_);
        D3D12_RANGE written_range{0u, 0u};
        readback_buf_->Unmap(0, &written_range);
        out_readback_ms = (FPlatformTime::Seconds() - tr0) * 1000.0;
        return true;
    }

    bool ReadbackColorRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) override {
        double wait_ms = 0.0, readback_ms = 0.0;
        return ReadbackColorRGBA8Timed(out_rgba8, out_w, out_h, wait_ms, readback_ms);
    }

    bool ReadbackVelocityBufferRG16F(std::vector<float>& out_rg, int& out_w, int& out_h) override {
        if (!initialized_ || !device_) return false;
        WaitForGpu();
        out_w = width_; out_h = height_;
        if (!velocity_rt_) {
            // Metal 3 parity (#156): when lazy Aux MRT was skipped on a large static scene, return zeroed velocity buffer.
            out_rg.assign(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 2u, 0.0f);
            return true;
        }
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
        auto desc = velocity_rt_->GetDesc();
        device_->GetCopyableFootprints(&desc, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
        if (total_bytes == 0u) return false;
        if (!velocity_rb_ || velocity_rb_->GetDesc().Width < total_bytes) {
            auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
            auto rb_rd = MakeBufferDesc(total_bytes);
            if (FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_rd,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                        IID_PPV_ARGS(&velocity_rb_))) || !velocity_rb_) {
                return false;
            }
        }
        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        D3D12_TEXTURE_COPY_LOCATION src{velocity_rt_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION dst{velocity_rb_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        dst.PlacedFootprint = fp;
        cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        uint8_t* mapped = nullptr;
        if (FAILED(velocity_rb_->Map(0, nullptr, reinterpret_cast<void**>(&mapped)))) return false;
        out_rg.resize(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 2u);
        for (int y = 0; y < height_; ++y) {
            const float* row = reinterpret_cast<const float*>(mapped + static_cast<size_t>(y) * fp.Footprint.RowPitch);
            std::memcpy(out_rg.data() + static_cast<size_t>(y) * static_cast<size_t>(width_) * 2u,
                        row, static_cast<size_t>(width_) * 2u * sizeof(float));
        }
        velocity_rb_->Unmap(0, nullptr);
        return true;
    }

    bool ReadbackActorPickIds(std::vector<uint32_t>& out_ids, int& out_w, int& out_h) override {
        if (!initialized_ || !device_) return false;
        WaitForGpu();
        out_w = width_; out_h = height_;
        if (!actor_pick_rt_) {
            // Metal 3 parity (#156): when lazy Aux MRT was skipped on a large static scene, return zeroed pick buffer.
            out_ids.assign(static_cast<size_t>(width_) * static_cast<size_t>(height_), 0u);
            return true;
        }
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
        auto desc = actor_pick_rt_->GetDesc();
        device_->GetCopyableFootprints(&desc, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
        if (total_bytes == 0u) return false;
        if (!pick_rb_ || pick_rb_->GetDesc().Width < total_bytes) {
            auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
            auto rb_rd = MakeBufferDesc(total_bytes);
            if (FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_rd,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                        IID_PPV_ARGS(&pick_rb_))) || !pick_rb_) {
                return false;
            }
        }
        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        D3D12_TEXTURE_COPY_LOCATION src{actor_pick_rt_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION dst{pick_rb_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        dst.PlacedFootprint = fp;
        cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        uint8_t* mapped = nullptr;
        if (FAILED(pick_rb_->Map(0, nullptr, reinterpret_cast<void**>(&mapped)))) return false;
        out_ids.resize(static_cast<size_t>(width_) * static_cast<size_t>(height_));
        for (int y = 0; y < height_; ++y) {
            const uint32_t* row = reinterpret_cast<const uint32_t*>(mapped + static_cast<size_t>(y) * fp.Footprint.RowPitch);
            std::memcpy(out_ids.data() + static_cast<size_t>(y) * static_cast<size_t>(width_),
                        row, static_cast<size_t>(width_) * sizeof(uint32_t));
        }
        pick_rb_->Unmap(0, nullptr);
        return true;
    }

    bool ReadbackHdrColorRGBA16F(std::vector<float>& out_rgba, int& out_w, int& out_h) override {
        if (!initialized_ || !device_ || !queue_ || !cmd_alloc_ || !cmd_list_ || !hdr_color_) return false;
        WaitForGpu();
        out_w = width_;
        out_h = height_;
        D3D12_RESOURCE_DESC desc = hdr_color_->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT num_rows = 0;
        UINT64 row_bytes = 0, total_bytes = 0;
        device_->GetCopyableFootprints(&desc, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
        if (total_bytes == 0) return false;

        D3D12_HEAP_PROPERTIES rb_hp{};
        rb_hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rb_desc{};
        rb_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rb_desc.Width = total_bytes;
        rb_desc.Height = 1;
        rb_desc.DepthOrArraySize = 1;
        rb_desc.MipLevels = 1;
        rb_desc.Format = DXGI_FORMAT_UNKNOWN;
        rb_desc.SampleDesc.Count = 1;
        rb_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> staging;
        if (FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_desc,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                    IID_PPV_ARGS(&staging))) || !staging) {
            return false;
        }

        const D3D12_RESOURCE_STATES srv_state =
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        D3D12_RESOURCE_BARRIER to_src = MakeTransition(hdr_color_.Get(), srv_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd_list_->ResourceBarrier(1, &to_src);
        D3D12_TEXTURE_COPY_LOCATION src{hdr_color_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION dst{staging.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        dst.PlacedFootprint = fp;
        cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        D3D12_RESOURCE_BARRIER to_srv = MakeTransition(hdr_color_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, srv_state);
        cmd_list_->ResourceBarrier(1, &to_srv);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        const uint8_t* mapped = nullptr;
        if (FAILED(staging->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&mapped)))) || !mapped) {
            return false;
        }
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
        out_rgba.resize(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 4u);
        for (int y = 0; y < height_; ++y) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(mapped + static_cast<size_t>(y) * fp.Footprint.RowPitch);
            float* dst_row = out_rgba.data() + static_cast<size_t>(y) * static_cast<size_t>(width_) * 4u;
            for (int x = 0; x < width_; ++x) {
                dst_row[x * 4 + 0] = halfToFloat(row[x * 4 + 0]);
                dst_row[x * 4 + 1] = halfToFloat(row[x * 4 + 1]);
                dst_row[x * 4 + 2] = halfToFloat(row[x * 4 + 2]);
                dst_row[x * 4 + 3] = halfToFloat(row[x * 4 + 3]);
            }
        }
        staging->Unmap(0, nullptr);
        return true;
    }

    bool ReadbackGBufferContactSheetRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) override {
        if (!initialized_ || !device_ || !offscreen_color_ || !offscreen_depth_) return false;
        EnsureContactSheetPipeline();
        if (!contact_sheet_pso_ || !contact_sheet_rs_) return false;
        // Issue #156: Lazily allocate contact sheet texture + readback buffer only when requested!
        if (!contact_sheet_tex_ || !contact_sheet_rb_) {
            auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
            auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
            D3D12_RESOURCE_DESC csd{};
            csd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            csd.Width = static_cast<UINT64>(width_);
            csd.Height = static_cast<UINT>(height_);
            csd.DepthOrArraySize = 1;
            csd.MipLevels = 1;
            csd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            csd.SampleDesc.Count = 1;
            csd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &csd,
                                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                        IID_PPV_ARGS(&contact_sheet_tex_))) || !contact_sheet_tex_) {
                return false;
            }
            if (contact_sheet_uav_ == 0u) contact_sheet_uav_ = next_srv_index_++;
            D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
            uav.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            D3D12_CPU_DESCRIPTOR_HANDLE uh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            uh.ptr += static_cast<SIZE_T>(contact_sheet_uav_) * srv_step_;
            device_->CreateUnorderedAccessView(contact_sheet_tex_.Get(), nullptr, &uav, uh);

            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp_init{};
            UINT num_rows_init = 0; UINT64 row_bytes_init = 0, total_bytes_init = 0;
            device_->GetCopyableFootprints(&csd, 0, 1, 0, &fp_init, &num_rows_init, &row_bytes_init, &total_bytes_init);
            auto rb_rd = MakeBufferDesc(std::max<UINT64>(total_bytes_init, 256ull));
            if (FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_rd,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                        IID_PPV_ARGS(&contact_sheet_rb_))) || !contact_sheet_rb_) {
                return false;
            }
        }
        WaitForGpu();
        out_w = width_; out_h = height_;
        D3D12_RESOURCE_DESC csd = contact_sheet_tex_->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
        device_->GetCopyableFootprints(&csd, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
        auto gpuH = [&](uint32_t idx) {
            D3D12_GPU_DESCRIPTOR_HANDLE h = srv_heap_->GetGPUDescriptorHandleForHeapStart();
            h.ptr += static_cast<SIZE_T>(idx) * srv_step_;
            return h;
        };
        const bool has_vel = (velocity_rt_ != nullptr && velocity_srv_index_ != 0u);
        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), contact_sheet_pso_.Get());
        ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get()};
        cmd_list_->SetDescriptorHeaps(1, heaps);
        D3D12_RESOURCE_BARRIER bIn[3]{};
        UINT bInCnt = 0u;
        bIn[bInCnt++] = MakeTransition(offscreen_color_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (has_vel) {
            bIn[bInCnt++] = MakeTransition(velocity_rt_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        bIn[bInCnt++] = MakeTransition(offscreen_depth_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cmd_list_->ResourceBarrier(bInCnt, bIn);
        cmd_list_->SetComputeRootSignature(contact_sheet_rs_.Get());
        cmd_list_->SetComputeRootDescriptorTable(0, gpuH(offscreen_color_srv_index_));
        cmd_list_->SetComputeRootDescriptorTable(1, gpuH(normal_rough_srv_index_));
        cmd_list_->SetComputeRootDescriptorTable(2, gpuH(offscreen_depth_srv_index_));
        cmd_list_->SetComputeRootDescriptorTable(3, gpuH(has_vel ? velocity_srv_index_ : zero_hdr_srv_index_));
        cmd_list_->SetComputeRootDescriptorTable(4, gpuH(contact_sheet_uav_));
        cmd_list_->Dispatch((static_cast<UINT>(width_) + 7u) / 8u, (static_cast<UINT>(height_) + 7u) / 8u, 1u);
        D3D12_RESOURCE_BARRIER bCopy[4]{};
        UINT bCopyCnt = 0u;
        bCopy[bCopyCnt++] = MakeTransition(contact_sheet_tex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        bCopy[bCopyCnt++] = MakeTransition(offscreen_color_.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
        if (has_vel) {
            bCopy[bCopyCnt++] = MakeTransition(velocity_rt_.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
        }
        bCopy[bCopyCnt++] = MakeTransition(offscreen_depth_.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        cmd_list_->ResourceBarrier(bCopyCnt, bCopy);
        D3D12_TEXTURE_COPY_LOCATION src{contact_sheet_tex_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION dst{contact_sheet_rb_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        dst.PlacedFootprint = fp;
        cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        auto csBack = MakeTransition(contact_sheet_tex_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd_list_->ResourceBarrier(1, &csBack);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        uint8_t* mapped = nullptr;
        if (FAILED(contact_sheet_rb_->Map(0, nullptr, reinterpret_cast<void**>(&mapped))) || !mapped) return false;
        out_rgba8.resize(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 4u);
        for (int y = 0; y < height_; ++y) {
            std::memcpy(out_rgba8.data() + static_cast<size_t>(y) * width_ * 4u,
                        mapped + static_cast<size_t>(y) * fp.Footprint.RowPitch,
                        static_cast<size_t>(width_) * 4u);
        }
        contact_sheet_rb_->Unmap(0, nullptr);
        return true;
    }

    bool SaveLastFramePNG(const std::string& file_path) override {
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        if (!ReadbackColorRGBA8(rgba, w, h)) return false;
        return SaveRGBA8ToPngFile(file_path, rgba.data(), w, h, 1);
    }

private:
    void HarvestValidationErrors() {
        if (!info_queue_) return;
        UINT64 count = info_queue_->GetNumStoredMessages();
        uint32_t errs = 0;
        uint32_t warns = 0;
        for (UINT64 i = 0; i < count; ++i) {
            SIZE_T len = 0;
            if (FAILED(info_queue_->GetMessage(i, nullptr, &len)) || len == 0) continue;
            std::vector<uint8_t> buf(len);
            auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
            if (SUCCEEDED(info_queue_->GetMessage(i, msg, &len))) {
                const char* desc = msg->pDescription ? msg->pDescription : "D3D12 validation message";
                if (msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
                    msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION) {
                    errs++;
                    if (debug_layer_enabled_) {
                        std::fprintf(stderr, "[DX12Debug] %s\n", desc);
                    }
                    Telemetry::Get().EmitLog("LogOooDX12Debug", LogSeverity::Error, desc);
                } else if (msg->Severity == D3D12_MESSAGE_SEVERITY_WARNING) {
                    warns++;
                    if (debug_layer_enabled_) {
                        std::fprintf(stderr, "[DX12Debug][WARN] %s\n", desc);
                    }
                }
            }
        }
        if (errs > 0) g_dx12_validation_errors.fetch_add(errs, std::memory_order_release);
        if (warns > 0) g_dx12_validation_warnings.fetch_add(warns, std::memory_order_release);
        info_queue_->ClearStoredMessages();
    }

    void WaitForFenceValue(UINT64 target_val) {
        if (target_val == 0u || !fence_ || !fence_event_) return;
        if (fence_->GetCompletedValue() < target_val) {
            fence_->SetEventOnCompletion(target_val, fence_event_);
            WaitForSingleObject(fence_event_, INFINITE);
        }
    }

    bool HasPendingTimestampSlots() const {
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            if (frame_ts_pending_[s]) return true;
        }
        return false;
    }

    void HarvestFrameTimestampsForSlot(uint32_t slot) {
        if (slot >= kMaxFramesInFlight || !frame_ts_pending_[slot]) return;
        if (fence_ && fence_->GetCompletedValue() < frame_fence_vals_[slot]) return;
        frame_ts_pending_[slot] = false;
        if (!ts_readback_buf_ || timestamp_freq_ == 0u) return;

        const uint32_t ts_base = slot * kTsQueriesPerSlot;
        const SIZE_T byte_off = static_cast<SIZE_T>(ts_base) * sizeof(uint64_t);
        const SIZE_T byte_len = static_cast<SIZE_T>(kTsQueriesPerSlot) * sizeof(uint64_t);
        D3D12_RANGE rr{byte_off, byte_off + byte_len};
        uint8_t* raw = nullptr;
        if (FAILED(ts_readback_buf_->Map(0, &rr, reinterpret_cast<void**>(&raw))) || !raw) return;
        const uint64_t* tp = reinterpret_cast<const uint64_t*>(raw + byte_off);
        const double to_ms = 1000.0 / static_cast<double>(timestamp_freq_);
        double gpu_ms = 0.0;
        if (tp[1] >= tp[0]) {
            gpu_ms = static_cast<double>(tp[1] - tp[0]) * to_ms;
        }
        last_frame_gpu_ms_ = gpu_ms;
        if (frame_ts_seq_[slot] > 0u) {
            completed_gpu_frames_.emplace_back(frame_ts_seq_[slot], gpu_ms);
            if (completed_gpu_frames_.size() > 4096u) {
                completed_gpu_frames_.erase(completed_gpu_frames_.begin(),
                                            completed_gpu_frames_.begin() + static_cast<std::ptrdiff_t>(completed_gpu_frames_.size() - 4096u));
            }
        }
        last_pass_timings_.clear();
        last_frame_timing_summary_ = GpuFrameTimingSummary{};
        last_frame_timing_summary_.stage_boundary_counters_supported = false;
        last_frame_timing_summary_.stage_boundary_counters_enabled = false;
        last_frame_timing_summary_.source = EGpuPassTimingSource::HardwarePassTimestamps;
        last_frame_timing_summary_.coverage = EGpuPassTimingCoverage::Full;
        last_frame_timing_summary_.has_command_buffer_gpu_ms = (gpu_ms > 0.0);
        last_frame_timing_summary_.command_buffer_gpu_ms = gpu_ms;
        last_frame_timing_summary_.clock_calibration.method = "gpu_timestamp_frequency";
        last_frame_timing_summary_.clock_calibration.valid = true;
        last_frame_timing_summary_.clock_calibration.ns_per_gpu_tick = 1e9 / static_cast<double>(timestamp_freq_);
        bool saw_ibl = false;
        double sum_ms = 0.0;
        for (const auto& p : frame_ts_passes_slot_[slot]) {
            if (p.q_start >= kTsQueriesPerSlot || p.q_end >= kTsQueriesPerSlot) continue;
            const bool ok_ts = (tp[p.q_end] >= tp[p.q_start]);
            const double pms = ok_ts ? (static_cast<double>(tp[p.q_end] - tp[p.q_start]) * to_ms) : 0.0;
            PassTimingEntry pe{};
            pe.name = p.name;
            pe.cpu_ms = pms;
            pe.gpu_ms = pms;
            pe.source = ok_ts ? EGpuPassTimingSource::HardwarePassTimestamps : EGpuPassTimingSource::Unavailable;
            pe.coverage = ok_ts ? EGpuPassTimingCoverage::Full : EGpuPassTimingCoverage::None;
            pe.has_measured_gpu = ok_ts;
            pe.has_span = ok_ts;
            pe.gpu_active_ms = pms;
            pe.gpu_span_ms = pms;
            pe.span_start_ms = (tp[p.q_start] >= tp[0]) ? (static_cast<double>(tp[p.q_start] - tp[0]) * to_ms) : 0.0;
            pe.span_end_ms = (tp[p.q_end] >= tp[0]) ? (static_cast<double>(tp[p.q_end] - tp[0]) * to_ms) : pe.span_start_ms;
            pe.encoders_total = 1u;
            pe.encoders_sampled = ok_ts ? 1u : 0u;
            pe.encoders_complete = ok_ts ? 1u : 0u;
            last_frame_timing_summary_.encoders_total++;
            if (ok_ts) {
                last_frame_timing_summary_.encoders_sampled++;
                last_frame_timing_summary_.encoders_complete++;
                sum_ms += pms;
            }
            last_pass_timings_.push_back(std::move(pe));
            if (std::strcmp(p.name, "SkyIBL_Prefilter") == 0) saw_ibl = true;
        }
        if (!saw_ibl && sky_ibl_valid_) {
            PassTimingEntry pe{};
            pe.name = "SkyIBL_Prefilter";
            pe.source = EGpuPassTimingSource::NoGpuWork;
            pe.coverage = EGpuPassTimingCoverage::None;
            last_pass_timings_.push_back(std::move(pe));
        }
        if (last_frame_timing_summary_.encoders_sampled > 0u) {
            last_frame_timing_summary_.has_timeline_metrics = true;
            last_frame_timing_summary_.sampled_timeline_span_ms = gpu_ms;
            last_frame_timing_summary_.sampled_active_union_ms = sum_ms;
            last_frame_timing_summary_.sum_pass_active_ms = sum_ms;
            last_frame_timing_summary_.sum_pass_span_ms = sum_ms;
            last_frame_timing_summary_.total_timeline_gap_ms = std::max(0.0, gpu_ms - sum_ms);
        }
        D3D12_RANGE wr{0u, 0u};
        ts_readback_buf_->Unmap(0, &wr);
    }

    void HarvestCompletedTimestampsNonBlocking() {
        if (!fence_) return;
        const UINT64 completed = fence_->GetCompletedValue();
        // Harvest in ascending frame sequence order so last_frame_gpu_ms_ / last_pass_timings_ always reflect newest completed frame
        uint32_t order[kMaxFramesInFlight]{};
        uint32_t cnt = 0u;
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            if (frame_ts_pending_[s] && completed >= frame_fence_vals_[s]) {
                order[cnt++] = s;
            }
        }
        if (cnt == 2u && frame_ts_seq_[order[0]] > frame_ts_seq_[order[1]]) {
            std::swap(order[0], order[1]);
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            HarvestFrameTimestampsForSlot(order[i]);
        }
    }

    void WaitForGpu() {
        if (!queue_ || !fence_ || !fence_event_) return;
        const UINT64 val = ++fence_val_;
        queue_->Signal(fence_.Get(), val);
        if (fence_->GetCompletedValue() < val) {
            fence_->SetEventOnCompletion(val, fence_event_);
            WaitForSingleObject(fence_event_, INFINITE);
        }
        if (async_compute_queue_ && async_compute_fence_ && async_compute_fence_val_ > 0u) {
            if (async_compute_fence_->GetCompletedValue() < async_compute_fence_val_) {
                async_compute_fence_->SetEventOnCompletion(async_compute_fence_val_, fence_event_);
                WaitForSingleObject(fence_event_, INFINITE);
            }
        }
        HarvestCompletedTimestampsNonBlocking();
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            // Issue #157 SAFETY: Never destroy transient buffers belonging to the slot currently being recorded
            // (e.g. skinning bone/delta upload buffers held by raw pointer before VisBuf pool growth WaitForGpu!).
            if (s != active_recording_slot_) {
                frame_transient_bufs_[s].clear();
            }
        }
    }

    struct BufferUploadItemDX12 {
        const void* src = nullptr;
        UINT64 bytes = 0;
        ComPtr<ID3D12Resource>* out_res = nullptr;
        D3D12_RESOURCE_STATES final_state = D3D12_RESOURCE_STATE_COMMON;
    };

    struct PendingDefaultUploadDX12 {
        ComPtr<ID3D12Resource> dst;
        UINT64 src_offset = 0;
        UINT64 bytes = 0;
        D3D12_RESOURCE_STATES final_state = D3D12_RESOURCE_STATE_COMMON;
    };

    struct PendingTexUploadDX12 {
        ComPtr<ID3D12Resource> dst;
        ComPtr<ID3D12Resource> staging;
        std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> footprints;
        D3D12_RESOURCE_STATES final_state =
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    };

    bool FlushPendingDefaultUploads() {
        if (pending_default_uploads_.empty() && pending_tex_uploads_.empty()) return true;
        if (!device_ || !cmd_alloc_ || !cmd_list_ || !queue_) {
            pending_default_uploads_.clear();
            pending_upload_bytes_.clear();
            pending_tex_uploads_.clear();
            pending_tex_staging_bytes_ = 0u;
            return false;
        }
        if (!pending_default_uploads_.empty()) {
            const UINT64 total_bytes = std::max<UINT64>(static_cast<UINT64>(pending_upload_bytes_.size()), 16ull);
            if (!upload_staging_buf_ || total_bytes > upload_staging_cap_) {
                const UINT64 new_cap = std::max<UINT64>(total_bytes, std::max<UINT64>(upload_staging_cap_ * 2ull, 256ull * 1024ull));
                auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
                auto srd = MakeBufferDesc(new_cap);
                ComPtr<ID3D12Resource> stg;
                if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &srd,
                                                            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&stg)))) {
                    pending_default_uploads_.clear();
                    pending_upload_bytes_.clear();
                    pending_tex_uploads_.clear();
                    pending_tex_staging_bytes_ = 0u;
                    return false;
                }
                upload_staging_buf_ = std::move(stg);
                upload_staging_cap_ = new_cap;
            }
            uint8_t* sp = nullptr;
            if (FAILED(upload_staging_buf_->Map(0, nullptr, reinterpret_cast<void**>(&sp))) || !sp) {
                pending_default_uploads_.clear();
                pending_upload_bytes_.clear();
                pending_tex_uploads_.clear();
                pending_tex_staging_bytes_ = 0u;
                return false;
            }
            if (!pending_upload_bytes_.empty()) {
                std::memcpy(sp, pending_upload_bytes_.data(), pending_upload_bytes_.size());
            } else {
                std::memset(sp, 0, 16u);
            }
            upload_staging_buf_->Unmap(0, nullptr);
        }

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        std::vector<D3D12_RESOURCE_BARRIER> bars;
        bars.reserve(pending_default_uploads_.size() + pending_tex_uploads_.size());
        for (const auto& u : pending_default_uploads_) {
            cmd_list_->CopyBufferRegion(u.dst.Get(), 0u, upload_staging_buf_.Get(), u.src_offset, u.bytes);
            if (u.final_state != D3D12_RESOURCE_STATE_COPY_DEST) {
                bars.push_back(MakeTransition(u.dst.Get(), D3D12_RESOURCE_STATE_COPY_DEST, u.final_state));
            }
        }
        // Issue #146: Flush all queued texture uploads in ONE GPU submission (replaces 149+ per-texture WaitForGpu stalls!)
        for (const auto& t : pending_tex_uploads_) {
            if (!t.dst || !t.staging) continue;
            for (UINT m = 0u; m < static_cast<UINT>(t.footprints.size()); ++m) {
                D3D12_TEXTURE_COPY_LOCATION src_loc{t.staging.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                src_loc.PlacedFootprint = t.footprints[m];
                D3D12_TEXTURE_COPY_LOCATION dst_loc{t.dst.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                dst_loc.SubresourceIndex = m;
                cmd_list_->CopyTextureRegion(&dst_loc, 0u, 0u, 0u, &src_loc, nullptr);
            }
            if (t.final_state != D3D12_RESOURCE_STATE_COPY_DEST) {
                bars.push_back(MakeTransition(t.dst.Get(), D3D12_RESOURCE_STATE_COPY_DEST, t.final_state));
            }
        }
        if (!bars.empty()) {
            cmd_list_->ResourceBarrier(static_cast<UINT>(bars.size()), bars.data());
        }
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        pending_default_uploads_.clear();
        pending_upload_bytes_.clear();
        if (pending_upload_bytes_.capacity() > kMaxPersistentUploadStagingBytes) {
            pending_upload_bytes_.shrink_to_fit();
        }
        pending_tex_uploads_.clear();
        pending_tex_staging_bytes_ = 0u;
        // Issue #156: Release Frame-1 burst staging buffer (>4 MB) immediately after flush so it never bloats peak VRAM!
        if (upload_staging_buf_ && upload_staging_cap_ > kMaxPersistentUploadStagingBytes) {
            upload_staging_buf_.Reset();
            upload_staging_cap_ = 0u;
        }
        return true;
    }

    bool QueueDefaultBufferUpload(const BufferUploadItemDX12* items, size_t count) {
        if (!device_ || !items || count == 0u) return false;
        constexpr size_t kMaxBatchBytes = 32u * 1024u * 1024u;
        size_t req_bytes = 0u;
        for (size_t i = 0; i < count; ++i) {
            req_bytes = (req_bytes + 15u) & ~15u;
            req_bytes += static_cast<size_t>(std::max<UINT64>(items[i].bytes, 16ull));
        }
        if ((!pending_default_uploads_.empty() || !pending_tex_uploads_.empty()) &&
            static_cast<UINT64>(pending_upload_bytes_.size()) + pending_tex_staging_bytes_ + static_cast<UINT64>(req_bytes) > kMaxBatchBytes) {
            if (!FlushPendingDefaultUploads()) return false;
        }
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        std::vector<ComPtr<ID3D12Resource>> dsts(count);
        for (size_t i = 0; i < count; ++i) {
            auto drd = MakeBufferDesc(std::max<UINT64>(items[i].bytes, 16ull));
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &drd,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&dsts[i])))) {
                return false;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            const size_t aligned_off = (pending_upload_bytes_.size() + 15u) & ~15u;
            const UINT64 copy_bytes = std::max<UINT64>(items[i].bytes, 16ull);
            pending_upload_bytes_.resize(aligned_off + static_cast<size_t>(copy_bytes), 0u);
            if (items[i].src && items[i].bytes > 0u) {
                std::memcpy(pending_upload_bytes_.data() + aligned_off, items[i].src, static_cast<size_t>(items[i].bytes));
            }
            if (items[i].out_res) *items[i].out_res = dsts[i];
            pending_default_uploads_.push_back({std::move(dsts[i]), static_cast<UINT64>(aligned_off), copy_bytes, items[i].final_state});
        }
        if (pending_upload_bytes_.size() >= kMaxBatchBytes) {
            if (!FlushPendingDefaultUploads()) return false;
        }
        return true;
    }

    static constexpr uint32_t kPsoLibrarySchemaVersion = 2u;

    std::filesystem::path GetPsoLibraryCachePath() const {
        return std::filesystem::path(shader_cache_path_) /
            ("ooo_pso_lib_v" + std::to_string(kPsoLibrarySchemaVersion) + "_" + std::to_string(adapter_vendor_id_) + ".bin");
    }

    void LoadPsoLibraryFromDisk() {
        pso_library_.Reset();
        pso_lib_backing_.clear();
        pso_lib_dirty_ = false;
        if (!device_ || shader_cache_path_.empty()) return;
        ComPtr<ID3D12Device1> dev1;
        if (FAILED(device_.As(&dev1)) || !dev1) return;
        std::filesystem::path p = GetPsoLibraryCachePath();
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (f) {
            const std::streamoff sz = f.tellg();
            if (sz > 0 && sz < (256ll * 1024ll * 1024ll)) {
                pso_lib_backing_.resize(static_cast<size_t>(sz));
                f.seekg(0, std::ios::beg);
                if (f.read(reinterpret_cast<char*>(pso_lib_backing_.data()), sz)) {
                    if (SUCCEEDED(dev1->CreatePipelineLibrary(pso_lib_backing_.data(), pso_lib_backing_.size(), IID_PPV_ARGS(&pso_library_))) && pso_library_) {
                        return;
                    }
                }
            }
            pso_lib_backing_.clear();
        }
        dev1->CreatePipelineLibrary(nullptr, 0u, IID_PPV_ARGS(&pso_library_));
    }

    void SavePsoLibraryToDisk() {
        if (!pso_library_ || !pso_lib_dirty_ || shader_cache_path_.empty()) return;
        const SIZE_T sz = pso_library_->GetSerializedSize();
        if (sz == 0u || sz > (256ull * 1024ull * 1024ull)) return;
        std::vector<uint8_t> buf(sz);
        if (FAILED(pso_library_->Serialize(buf.data(), sz))) return;
        std::error_code ec;
        std::filesystem::create_directories(shader_cache_path_, ec);
        std::filesystem::path final_p = GetPsoLibraryCachePath();
        std::filesystem::path tmp_p = final_p;
        tmp_p += ".tmp";
        {
            std::ofstream out(tmp_p, std::ios::binary | std::ios::trunc);
            if (!out) return;
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            if (!out.good()) return;
        }
        std::filesystem::rename(tmp_p, final_p, ec);
        if (ec) {
            std::filesystem::remove(final_p, ec);
            ec.clear();
            std::filesystem::rename(tmp_p, final_p, ec);
        }
        pso_lib_dirty_ = false;
    }

    std::wstring MakePsoCacheKey(const char* name, const void* bc0, size_t sz0,
                                 const void* bc1 = nullptr, size_t sz1 = 0u,
                                 const void* state_blob = nullptr, size_t state_sz = 0u) const {
        OooBlake3Hasher h;
        ooo_blake3_init(&h);
        const uint32_t ver = kPsoLibrarySchemaVersion;
        ooo_blake3_update(&h, &ver, sizeof(ver));
        ooo_blake3_update(&h, name, std::strlen(name));
        if (bc0 && sz0 > 0u) ooo_blake3_update(&h, bc0, sz0);
        if (bc1 && sz1 > 0u) ooo_blake3_update(&h, bc1, sz1);
        if (state_blob && state_sz > 0u) ooo_blake3_update(&h, state_blob, state_sz);
        uint8_t d[16];
        ooo_blake3_finalize(&h, d, 16);
        static const char kHex[] = "0123456789abcdef";
        std::string s = std::string(name) + "_";
        for (int i = 0; i < 8; ++i) {
            s.push_back(kHex[(d[i] >> 4) & 0xF]);
            s.push_back(kHex[d[i] & 0xF]);
        }
        return Utf8ToWide(s);
    }

    std::wstring MakeGraphicsPsoCacheKey(const char* name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc) const {
        // Hash pipeline state (RTVFormats, DSVFormat, blend, cull, depth, input layout) so state/format updates
        // (e.g., RTV[3] RGBA16F -> R11G11B10F or root sig bumps) NEVER collide with stale disk PSO library keys!
        struct GfxPsoStateKey {
            uint32_t num_rtv;
            uint32_t rtv_fmts[8];
            uint32_t dsv_fmt;
            uint32_t blend_en;
            uint32_t cull_mode;
            uint32_t depth_en;
            uint32_t depth_write;
            uint32_t depth_func;
            uint32_t input_elems;
            uint32_t sample_cnt;
        } sk{};
        sk.num_rtv = static_cast<uint32_t>(desc.NumRenderTargets);
        for (uint32_t i = 0u; i < 8u; ++i) sk.rtv_fmts[i] = static_cast<uint32_t>(desc.RTVFormats[i]);
        sk.dsv_fmt = static_cast<uint32_t>(desc.DSVFormat);
        sk.blend_en = static_cast<uint32_t>(desc.BlendState.RenderTarget[0].BlendEnable ? 1u : 0u);
        sk.cull_mode = static_cast<uint32_t>(desc.RasterizerState.CullMode);
        sk.depth_en = static_cast<uint32_t>(desc.DepthStencilState.DepthEnable ? 1u : 0u);
        sk.depth_write = static_cast<uint32_t>(desc.DepthStencilState.DepthWriteMask);
        sk.depth_func = static_cast<uint32_t>(desc.DepthStencilState.DepthFunc);
        sk.input_elems = static_cast<uint32_t>(desc.InputLayout.NumElements);
        sk.sample_cnt = static_cast<uint32_t>(desc.SampleDesc.Count);
        return MakePsoCacheKey(name, desc.VS.pShaderBytecode, desc.VS.BytecodeLength,
                               desc.PS.pShaderBytecode, desc.PS.BytecodeLength, &sk, sizeof(sk));
    }

    HRESULT CreateCachedGraphicsPSO(const char* name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc, ComPtr<ID3D12PipelineState>& out) {
        std::wstring key;
        if (pso_library_) {
            key = MakeGraphicsPsoCacheKey(name, desc);
            std::lock_guard<std::mutex> lk(pso_lib_mtx_);
            if (SUCCEEDED(pso_library_->LoadGraphicsPipeline(key.c_str(), &desc, IID_PPV_ARGS(&out))) && out) {
                return S_OK;
            }
        }
        // ID3D12Device::CreateGraphicsPipelineState is free-threaded — run outside pso_lib_mtx_ for multi-core #146 startup!
        HRESULT hr = device_->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&out));
        if (SUCCEEDED(hr) && out && pso_library_) {
            std::lock_guard<std::mutex> lk(pso_lib_mtx_);
            if (SUCCEEDED(pso_library_->StorePipeline(key.c_str(), out.Get()))) {
                pso_lib_dirty_ = true;
            }
        }
        return hr;
    }

    HRESULT CreateCachedComputePSO(const char* name, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc, ComPtr<ID3D12PipelineState>& out) {
        std::wstring key;
        if (pso_library_) {
            key = MakePsoCacheKey(name, desc.CS.pShaderBytecode, desc.CS.BytecodeLength);
            std::lock_guard<std::mutex> lk(pso_lib_mtx_);
            if (SUCCEEDED(pso_library_->LoadComputePipeline(key.c_str(), &desc, IID_PPV_ARGS(&out))) && out) {
                return S_OK;
            }
        }
        // ID3D12Device::CreateComputePipelineState is free-threaded — run outside pso_lib_mtx_ for multi-core #146 startup!
        HRESULT hr = device_->CreateComputePipelineState(&desc, IID_PPV_ARGS(&out));
        if (SUCCEEDED(hr) && out && pso_library_) {
            std::lock_guard<std::mutex> lk(pso_lib_mtx_);
            if (SUCCEEDED(pso_library_->StorePipeline(key.c_str(), out.Get()))) {
                pso_lib_dirty_ = true;
            }
        }
        return hr;
    }

    void PrecompileShadersParallel(const std::string& source,
                                   const std::vector<std::pair<const char*, const char*>>& jobs) {
        if (!dxc_.IsReady() || source.empty() || jobs.empty()) return;
        struct MissJob { const char* entry; const char* target; std::string key; };
        std::vector<MissJob> misses;
        misses.reserve(jobs.size());
        for (const auto& j : jobs) {
            const std::string key = ComputeDxilCacheKey(source, j.first, j.second);
            if (dxil_mem_cache_.find(key) != dxil_mem_cache_.end()) continue;
            if (!shader_cache_path_.empty()) {
                std::filesystem::path cp = std::filesystem::path(shader_cache_path_) / (key + ".dxil");
                std::ifstream f(cp, std::ios::binary | std::ios::ate);
                if (f) {
                    const std::streamoff sz = f.tellg();
                    if (sz >= 32) {
                        std::vector<uint8_t> cached(static_cast<size_t>(sz));
                        f.seekg(0, std::ios::beg);
                        if (f.read(reinterpret_cast<char*>(cached.data()), sz)) {
                            dxil_mem_cache_[key] = std::move(cached);
                            continue;
                        }
                    }
                }
            }
            misses.push_back({j.first, j.second, key});
        }
        if (misses.size() <= 1u) return;
        if (!shader_cache_path_.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(shader_cache_path_, ec);
        }
        const size_t hw = std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()));
        const size_t num_workers = std::min<size_t>(16u, std::min<size_t>(hw, misses.size()));
        std::atomic<size_t> next_idx{0u};
        std::mutex cache_mtx;
        std::vector<std::thread> workers;
        workers.reserve(num_workers);
        for (size_t w = 0; w < num_workers; ++w) {
            workers.emplace_back([&]() {
                HRESULT com_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
                const bool com_uninit = (com_hr == S_OK || com_hr == S_FALSE);
                {
                    ComPtr<IDxcCompiler3> local_comp;
                    if (dxc_.CreateThreadCompiler(local_comp)) {
                        for (;;) {
                            const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                            if (i >= misses.size()) break;
                            std::vector<uint8_t> dxil;
                            if (dxc_.CompileFromSourceWithLocal(source, misses[i].entry, misses[i].target, dxil, local_comp.Get())) {
                                if (!shader_cache_path_.empty()) {
                                    std::filesystem::path cp = std::filesystem::path(shader_cache_path_) / (misses[i].key + ".dxil");
                                    std::ofstream out(cp, std::ios::binary | std::ios::trunc);
                                    if (out) out.write(reinterpret_cast<const char*>(dxil.data()), static_cast<std::streamsize>(dxil.size()));
                                }
                                std::lock_guard<std::mutex> lk(cache_mtx);
                                dxil_mem_cache_[misses[i].key] = std::move(dxil);
                            }
                        }
                    }
                }
                if (com_uninit) CoUninitialize();
            });
        }
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
    }

    bool CompileShaderCached(const std::string& source,
                             const char* entry,
                             const char* target_sm6,
                             std::vector<uint8_t>& out_bytes,
                             bool allow_fxc_fallback = true) {
        out_bytes.clear();
        const std::string key = ComputeDxilCacheKey(source, entry, target_sm6);
        auto it = dxil_mem_cache_.find(key);
        if (it != dxil_mem_cache_.end()) {
            out_bytes = it->second;
            last_shader_cache_hit_ = true;
            return true;
        }
        if (!shader_cache_path_.empty()) {
            std::filesystem::path cp = std::filesystem::path(shader_cache_path_) / (key + ".dxil");
            std::ifstream f(cp, std::ios::binary | std::ios::ate);
            if (f) {
                const std::streamoff sz = f.tellg();
                if (sz >= 32) {
                    std::vector<uint8_t> cached(static_cast<size_t>(sz));
                    f.seekg(0, std::ios::beg);
                    if (f.read(reinterpret_cast<char*>(cached.data()), sz)) {
                        out_bytes = cached;
                        dxil_mem_cache_[key] = std::move(cached);
                        last_shader_cache_hit_ = true;
                        return true;
                    }
                }
            }
        }
        last_shader_cache_hit_ = false;
        std::string err;
        if (dxc_.IsReady() && dxc_.CompileFromSource(source, entry, target_sm6, out_bytes, &err)) {
            dxil_mem_cache_[key] = out_bytes;
            if (!shader_cache_path_.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(shader_cache_path_, ec);
                std::ofstream out(std::filesystem::path(shader_cache_path_) / (key + ".dxil"), std::ios::binary | std::ios::trunc);
                if (out) out.write(reinterpret_cast<const char*>(out_bytes.data()), static_cast<std::streamsize>(out_bytes.size()));
            }
            return true;
        }
        if (!err.empty()) {
            Telemetry::Get().EmitLog("LogOooDX12", LogSeverity::Warning,
                std::string("DXC compile warning (") + entry + "): " + err);
        }
        if (!allow_fxc_fallback) return false;
        std::string fxc_target = target_sm6;
        if (fxc_target.size() >= 3 && fxc_target.substr(fxc_target.size() - 3) == "6_5") {
            fxc_target.replace(fxc_target.size() - 3, 3, "5_1");
        }
        ComPtr<ID3DBlob> blob, err_blob;
        if (FAILED(D3DCompile(source.c_str(), source.size(), "ooo_dx12.hlsl", nullptr,
                              D3D_COMPILE_STANDARD_FILE_INCLUDE, entry, fxc_target.c_str(),
                              D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err_blob)) || !blob) {
            return false;
        }
        out_bytes.assign(static_cast<const uint8_t*>(blob->GetBufferPointer()),
                         static_cast<const uint8_t*>(blob->GetBufferPointer()) + blob->GetBufferSize());
        return true;
    }

    bool SerializeRootSig(const D3D12_ROOT_SIGNATURE_DESC& desc, ComPtr<ID3D12RootSignature>& out) {
        ComPtr<ID3DBlob> sig, err;
        HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err);
        if (FAILED(hr)) {
            if (err && err->GetBufferSize() > 0) {
                std::fprintf(stderr, "[DX12] SerializeRootSignature failed (0x%08lX): %.*s\n",
                             static_cast<unsigned long>(hr), static_cast<int>(err->GetBufferSize()),
                             static_cast<const char*>(err->GetBufferPointer()));
            }
            return false;
        }
        hr = device_->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&out));
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12] CreateRootSignature failed (0x%08lX)\n", static_cast<unsigned long>(hr));
            return false;
        }
        return true;
    }

    bool CreateComputePSO(const char* entry, ID3D12RootSignature* rs, ComPtr<ID3D12PipelineState>& out, const char* target = "cs_6_5") {
        std::vector<uint8_t> dxil;
        if (!CompileShaderCached(hlsl_source_, entry, target, dxil, false)) return false;
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature = rs;
        d.CS = {dxil.data(), dxil.size()};
        return SUCCEEDED(CreateCachedComputePSO(entry, d, out));
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC MakeBaseGfxDesc() const {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = gfx_root_sig_.Get();
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        d.SampleMask = UINT_MAX;
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 1;
        d.RTVFormats[0] = DXGI_FORMAT_B8G8R8A8_UNORM;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        return d;
    }

    static void EnableAlphaBlendDesc(D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) {
        auto& rt = d.BlendState.RenderTarget[0];
        rt.BlendEnable = TRUE;
        rt.SrcBlend = D3D12_BLEND_SRC_ALPHA; rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA; rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ONE; rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA; rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }

    void EnsureIndirectCullPipeline() {
        if (indirect_cull_pso_ || indirect_cull_pipeline_attempted_ || !device_ || hlsl_source_.empty()) return;
        indirect_cull_pipeline_attempted_ = true;
        D3D12_ROOT_PARAMETER p[4]{};
        p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[0].Descriptor = {17, 0};
        p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[1].Descriptor = {37, 0};
        p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[2].Descriptor = {18, 0};
        p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[3].Descriptor = {19, 0};
        D3D12_ROOT_SIGNATURE_DESC rs{4, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (indirect_cull_rs_ || SerializeRootSig(rs, indirect_cull_rs_)) {
            CreateComputePSO("indirect_cull_cs", indirect_cull_rs_.Get(), indirect_cull_pso_);
        }
    }

    void EnsureParticlePipelines() {
        if ((particle_sim_pso_ && particle_billboard_pso_) || particle_pipelines_attempted_ || !device_ || hlsl_source_.empty()) return;
        particle_pipelines_attempted_ = true;
        PrecompileShadersParallel(hlsl_source_, {
            {"particle_sim_cs", "cs_6_5"},
            {"particle_billboard_vs", "vs_6_5"},
            {"particle_billboard_ps", "ps_6_5"},
        });
        {
            D3D12_ROOT_PARAMETER p[2]{};
            p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[0].Descriptor = {9, 0};
            p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[1].Descriptor = {15, 0};
            D3D12_ROOT_SIGNATURE_DESC rs{2, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (particle_sim_rs_ || SerializeRootSig(rs, particle_sim_rs_)) {
                CreateComputePSO("particle_sim_cs", particle_sim_rs_.Get(), particle_sim_pso_);
            }
        }
        {
            D3D12_ROOT_PARAMETER bp[2]{};
            bp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; bp[0].Descriptor = {0, 0};
            bp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; bp[1].Descriptor = {27, 0};
            D3D12_ROOT_SIGNATURE_DESC brs{2, bp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            std::vector<uint8_t> pbvs, pbps;
            if ((particle_billboard_rs_ || SerializeRootSig(brs, particle_billboard_rs_)) &&
                CompileShaderCached(hlsl_source_, "particle_billboard_vs", "vs_6_5", pbvs, false) &&
                CompileShaderCached(hlsl_source_, "particle_billboard_ps", "ps_6_5", pbps, false)) {
                auto d = MakeBaseGfxDesc();
                d.pRootSignature = particle_billboard_rs_.Get();
                d.InputLayout = {nullptr, 0};
                d.VS = {pbvs.data(), pbvs.size()};
                d.PS = {pbps.data(), pbps.size()};
                d.NumRenderTargets = 1;
                d.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
                d.DepthStencilState.DepthEnable = TRUE;
                d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
                d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
                EnableAlphaBlendDesc(d);
                CreateCachedGraphicsPSO("particle_billboard_pso", d, particle_billboard_pso_);
            }
        }
    }

    void EnsureVisBufPipelines() {
        if (visbuf_shade_pso_ || visbuf_pipelines_attempted_ || !device_ || hlsl_source_.empty()) return;
        visbuf_pipelines_attempted_ = true;
        std::vector<std::pair<const char*, const char*>> jobs = {
            {"visbuf_clear_cs", "cs_6_5"},
            {"visbuf_sw_raster_cs", "cs_6_5"},
            {"visbuf_classify_cs", "cs_6_5"},
            {"visbuf_shade_cs", "cs_6_5"},
            {"visbuf_build_tasks_cs", "cs_6_5"},
        };
        if (visbuf_sm66_supported_) {
            jobs.push_back({"visbuf_sw_raster_sm66_cs", "cs_6_6"});
            jobs.push_back({"visbuf_shade_sm66_cs", "cs_6_6"});
        }
        PrecompileShadersParallel(hlsl_source_, jobs);

        D3D12_ROOT_PARAMETER pc[3]{};
        pc[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pc[0].Descriptor = {23, 0};
        pc[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pc[1].Descriptor = {27, 0};
        pc[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pc[2].Descriptor = {28, 0};
        D3D12_ROOT_SIGNATURE_DESC rs{3, pc, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (visbuf_clear_rs_ || SerializeRootSig(rs, visbuf_clear_rs_)) CreateComputePSO("visbuf_clear_cs", visbuf_clear_rs_.Get(), visbuf_clear_pso_);

        D3D12_ROOT_PARAMETER pr[10]{};
        pr[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pr[0].Descriptor = {23, 0};
        for (UINT i = 0; i < 6; ++i) { pr[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pr[1 + i].Descriptor = {51u + i, 0}; }
        pr[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pr[7].Descriptor = {27, 0};
        pr[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pr[8].Descriptor = {28, 0};
        pr[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pr[9].Descriptor = {30, 0};
        D3D12_ROOT_SIGNATURE_DESC rsr{10, pr, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (visbuf_raster_rs_ || SerializeRootSig(rsr, visbuf_raster_rs_)) CreateComputePSO("visbuf_sw_raster_cs", visbuf_raster_rs_.Get(), visbuf_sw_raster_pso_);

        D3D12_ROOT_PARAMETER pcl[5]{};
        pcl[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pcl[0].Descriptor = {23, 0};
        pcl[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pcl[1].Descriptor = {51, 0};
        pcl[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pcl[2].Descriptor = {28, 0};
        pcl[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pcl[3].Descriptor = {29, 0};
        pcl[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pcl[4].Descriptor = {30, 0};
        D3D12_ROOT_SIGNATURE_DESC rscl{5, pcl, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (visbuf_classify_rs_ || SerializeRootSig(rscl, visbuf_classify_rs_)) CreateComputePSO("visbuf_classify_cs", visbuf_classify_rs_.Get(), visbuf_classify_pso_);

        D3D12_DESCRIPTOR_RANGE uavRng{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 31, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_ROOT_PARAMETER psh[10]{};
        psh[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; psh[0].Descriptor = {23, 0};
        for (UINT i = 0; i < 5; ++i) { psh[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; psh[1 + i].Descriptor = {51u + (i == 0 ? 0u : i + 1u), 0}; }
        psh[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; psh[6].Descriptor = {28, 0};
        psh[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; psh[7].Descriptor = {30, 0};
        psh[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; psh[8].DescriptorTable = {1, &uavRng};
        psh[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; psh[9].Descriptor = {29, 0};
        D3D12_ROOT_SIGNATURE_DESC rssh{10, psh, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (visbuf_shade_rs_ || SerializeRootSig(rssh, visbuf_shade_rs_)) CreateComputePSO("visbuf_shade_cs", visbuf_shade_rs_.Get(), visbuf_shade_pso_);

        D3D12_ROOT_PARAMETER pbt[6]{};
        pbt[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pbt[0].Descriptor = {23, 0};
        pbt[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pbt[1].Descriptor = {51, 0};
        pbt[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pbt[2].Descriptor = {53, 0};
        pbt[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pbt[3].Descriptor = {39, 0};
        pbt[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pbt[4].Descriptor = {40, 0};
        pbt[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pbt[5].Descriptor = {30, 0};
        D3D12_ROOT_SIGNATURE_DESC rsbt{6, pbt, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (visbuf_build_tasks_rs_ || SerializeRootSig(rsbt, visbuf_build_tasks_rs_)) {
            CreateComputePSO("visbuf_build_tasks_cs", visbuf_build_tasks_rs_.Get(), visbuf_build_tasks_pso_);
        }

        if (!visbuf_dispatch_cmd_sig_) {
            D3D12_INDIRECT_ARGUMENT_DESC iarg{};
            iarg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
            D3D12_COMMAND_SIGNATURE_DESC csdesc{};
            csdesc.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
            csdesc.NumArgumentDescs = 1u;
            csdesc.pArgumentDescs = &iarg;
            device_->CreateCommandSignature(&csdesc, nullptr, IID_PPV_ARGS(&visbuf_dispatch_cmd_sig_));
        }

        if (visbuf_sm66_supported_) {
            D3D12_ROOT_PARAMETER pr66[4]{};
            pr66[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pr66[0].Descriptor = {23, 0};
            pr66[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pr66[1].Descriptor = {27, 0};
            pr66[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pr66[2].Descriptor = {28, 0};
            pr66[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pr66[3].Descriptor = {30, 0};
            D3D12_ROOT_SIGNATURE_DESC rsr66{4, pr66, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED};
            const bool ok_r = (visbuf_raster_sm66_rs_ || SerializeRootSig(rsr66, visbuf_raster_sm66_rs_)) &&
                              CreateComputePSO("visbuf_sw_raster_sm66_cs", visbuf_raster_sm66_rs_.Get(), visbuf_sw_raster_sm66_pso_, "cs_6_6");

            D3D12_STATIC_SAMPLER_DESC ss{};
            ss.Filter = D3D12_FILTER_ANISOTROPIC;
            ss.MaxAnisotropy = 16;
            ss.AddressU = ss.AddressV = ss.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
            ss.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            ss.MinLOD = 0.0f;
            ss.MaxLOD = D3D12_FLOAT32_MAX;
            ss.ShaderRegister = 0;
            ss.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_PARAMETER psh66[5]{};
            psh66[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; psh66[0].Descriptor = {23, 0};
            psh66[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; psh66[1].Descriptor = {28, 0};
            psh66[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; psh66[2].Descriptor = {30, 0};
            psh66[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; psh66[3].DescriptorTable = {1, &uavRng};
            psh66[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; psh66[4].Descriptor = {29, 0};
            D3D12_ROOT_SIGNATURE_DESC rssh66{5, psh66, 1, &ss, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED};
            const bool ok_s = (visbuf_shade_sm66_rs_ || SerializeRootSig(rssh66, visbuf_shade_sm66_rs_)) &&
                              CreateComputePSO("visbuf_shade_sm66_cs", visbuf_shade_sm66_rs_.Get(), visbuf_shade_sm66_pso_, "cs_6_6");

            if (!ok_r || !ok_s) {
                visbuf_sm66_supported_ = false;
                visbuf_sm66_enabled_ = false;
                visbuf_sw_raster_sm66_pso_.Reset();
                visbuf_shade_sm66_pso_.Reset();
            }
        }
    }

    void EnsureClothHairPipelines() {
        if ((cloth_predict_pso_ && hair_sim_pso_) || cloth_hair_pipelines_attempted_ || !device_ || hlsl_source_.empty()) return;
        cloth_hair_pipelines_attempted_ = true;
        PrecompileShadersParallel(hlsl_source_, {
            {"cloth_predict_cs", "cs_6_5"},
            {"cloth_solve_cs", "cs_6_5"},
            {"cloth_apply_cs", "cs_6_5"},
            {"hair_sim_cs", "cs_6_5"},
        });
        D3D12_ROOT_PARAMETER pc[4]{};
        pc[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pc[0].Descriptor = {24, 0};
        pc[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pc[1].Descriptor = {32, 0};
        pc[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pc[2].Descriptor = {57, 0};
        pc[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pc[3].Descriptor = {33, 0};
        D3D12_ROOT_SIGNATURE_DESC rs{4, pc, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (cloth_rs_ || SerializeRootSig(rs, cloth_rs_)) {
            CreateComputePSO("cloth_predict_cs", cloth_rs_.Get(), cloth_predict_pso_);
            CreateComputePSO("cloth_solve_cs", cloth_rs_.Get(), cloth_solve_pso_);
            CreateComputePSO("cloth_apply_cs", cloth_rs_.Get(), cloth_apply_pso_);
        }
        D3D12_ROOT_PARAMETER ph[3]{};
        ph[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; ph[0].Descriptor = {24, 0};
        ph[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; ph[1].Descriptor = {58, 0};
        ph[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; ph[2].Descriptor = {34, 0};
        D3D12_ROOT_SIGNATURE_DESC rsh{3, ph, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (hair_rs_ || SerializeRootSig(rsh, hair_rs_)) CreateComputePSO("hair_sim_cs", hair_rs_.Get(), hair_sim_pso_);
    }

    void EnsureOceanPipelines() {
        if ((ocean_wave_pso_ && ocean_fft_final_pso_) || ocean_pipelines_attempted_ || !device_ || hlsl_source_.empty()) return;
        ocean_pipelines_attempted_ = true;
        PrecompileShadersParallel(hlsl_source_, {
            {"ocean_wave_cs", "cs_6_5"},
            {"ocean_fft_spectrum_cs", "cs_6_5"},
            {"ocean_fft_pass_cs", "cs_6_5"},
            {"ocean_fft_final_cs", "cs_6_5"},
        });
        D3D12_ROOT_PARAMETER pw[2]{};
        pw[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pw[0].Descriptor = {20, 0};
        pw[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pw[1].Descriptor = {24, 0};
        D3D12_ROOT_SIGNATURE_DESC rsw{2, pw, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (ocean_wave_rs_ || SerializeRootSig(rsw, ocean_wave_rs_)) CreateComputePSO("ocean_wave_cs", ocean_wave_rs_.Get(), ocean_wave_pso_);

        D3D12_ROOT_PARAMETER pf[7]{};
        pf[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pf[0].Descriptor = {20, 0};
        pf[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pf[1].Descriptor = {25, 0};
        pf[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pf[2].Descriptor = {42, 0};
        pf[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pf[3].Descriptor = {25, 0};
        pf[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pf[4].Descriptor = {24, 0};
        pf[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pf[5].Descriptor = {43, 0};
        pf[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pf[6].Descriptor = {44, 0};
        D3D12_ROOT_SIGNATURE_DESC rsf{7, pf, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (ocean_fft_rs_ || SerializeRootSig(rsf, ocean_fft_rs_)) {
            CreateComputePSO("ocean_fft_spectrum_cs", ocean_fft_rs_.Get(), ocean_fft_spec_pso_);
            CreateComputePSO("ocean_fft_pass_cs", ocean_fft_rs_.Get(), ocean_fft_pass_pso_);
            CreateComputePSO("ocean_fft_final_cs", ocean_fft_rs_.Get(), ocean_fft_final_pso_);
        }
    }

    void EnsureDecalPipeline() {
        if (decal_pso_ || decal_pipeline_attempted_ || !device_ || !gfx_root_sig_ || sky_vs_dxil_.empty() || hlsl_source_.empty()) return;
        decal_pipeline_attempted_ = true;
        std::vector<uint8_t> decalPS;
        if (CompileShaderCached(hlsl_source_, "decal_ps", "ps_6_5", decalPS, false) && !decalPS.empty()) {
            auto d = MakeBaseGfxDesc();
            d.VS = {sky_vs_dxil_.data(), sky_vs_dxil_.size()};
            d.PS = {decalPS.data(), decalPS.size()};
            d.DepthStencilState.DepthEnable = FALSE;
            d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
            d.DSVFormat = DXGI_FORMAT_UNKNOWN;
            EnableAlphaBlendDesc(d);
            CreateCachedGraphicsPSO("decal_pso", d, decal_pso_);
        }
    }

    void EnsureSubstrateWpoPipelines() {
        if ((pbr_wpo_mrt_pso_ && pbr_substrate_mrt_pso_) || substrate_wpo_pipelines_attempted_ || !device_ || !gfx_root_sig_ || pbr_vs_dxil_.empty() || hlsl_source_.empty()) return;
        substrate_wpo_pipelines_attempted_ = true;
        const char* pbr_ps_prof = visbuf_sm66_supported_ ? "ps_6_6" : "ps_6_5";
        PrecompileShadersParallel(hlsl_source_, {
            {"pbr_wpo_vs", "vs_6_5"},
            {"pbr_substrate_ps", "ps_6_5"},
        });
        std::vector<uint8_t> pbrWpoVS, pbrSubPS, pbrMrtPS;
        (void)CompileShaderCached(hlsl_source_, "pbr_wpo_vs", "vs_6_5", pbrWpoVS, false);
        (void)CompileShaderCached(hlsl_source_, "pbr_substrate_ps", "ps_6_5", pbrSubPS, false);
        (void)CompileShaderCached(hlsl_source_, "pbr_mrt_ps", pbr_ps_prof, pbrMrtPS, false);
        D3D12_INPUT_ELEMENT_DESC pbrLayout[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32_FLOAT,          0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"NORMAL",   0, DXGI_FORMAT_R16G16B16A16_SNORM, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT,          0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR",    0, DXGI_FORMAT_R8G8B8A8_UNORM,     0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        auto dp = MakeBaseGfxDesc();
        dp.InputLayout = {pbrLayout, 5};
        dp.NumRenderTargets = 4;
        dp.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        dp.RTVFormats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        dp.RTVFormats[2] = DXGI_FORMAT_R8G8B8A8_UNORM;
        dp.RTVFormats[3] = DXGI_FORMAT_R11G11B10_FLOAT;
        dp.BlendState.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        dp.BlendState.RenderTarget[2].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        dp.BlendState.RenderTarget[3].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        dp.DepthStencilState.DepthEnable = TRUE;
        dp.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        dp.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        if (!pbrWpoVS.empty() && !pbrMrtPS.empty()) {
            auto dw = dp;
            dw.VS = {pbrWpoVS.data(), pbrWpoVS.size()};
            dw.PS = {pbrMrtPS.data(), pbrMrtPS.size()};
            CreateCachedGraphicsPSO("pbr_wpo_mrt_pso", dw, pbr_wpo_mrt_pso_);
        }
        if (!pbrSubPS.empty()) {
            auto ds = dp;
            ds.VS = {pbr_vs_dxil_.data(), pbr_vs_dxil_.size()};
            ds.PS = {pbrSubPS.data(), pbrSubPS.size()};
            CreateCachedGraphicsPSO("pbr_substrate_mrt_pso", ds, pbr_substrate_mrt_pso_);
        }
    }

    void EnsureAuxMrtPipelines(bool need_skin = false) {
        if (!device_ || !gfx_root_sig_) return;
        if (aux_mrt_pso_ && (!need_skin || aux_mrt_skin_pso_)) return;
        if (aux_mrt_pipelines_attempted_ && (!need_skin || aux_mrt_skin_pso_)) return;
        D3D12_INPUT_ELEMENT_DESC pbrLayout[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32_FLOAT,          0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"NORMAL",   0, DXGI_FORMAT_R16G16B16A16_SNORM, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT,          0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR",    0, DXGI_FORMAT_R8G8B8A8_UNORM,     0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        if (!aux_mrt_pso_ && !aux_mrt_pipelines_attempted_) {
            aux_mrt_pipelines_attempted_ = true;
            static const char* kAuxMrtHlsl = R"(
cbuffer FrameCB : register(b0) {
    float4x4 view_proj;
    float4x4 inv_vp;
    float4x4 prev_vp;
    float4x4 cascade_vp[3];
    float4   cascade_splits;
    float4   camera_pos;
    float4   sun_dir;
    float4   sun_color;
    float4   sky_color;
    float4   post_params;
    float4   scene_tint;
    float4   shadow_params;
    float4   jitter_params;
    float4   pad_lights_post[107];
    float4   prev_camera_pos;
    float4   proj_depth_params;
    float4   curr_eye_clip;
    float4   prev_eye_clip;
};
cbuffer DrawCB  : register(b1) { float4x4 model; };
cbuffer PickCB  : register(b16) { float4x4 prev_model; uint4 pick_info; };
static float4 ProjectAuxCamRel(float4x4 m, float3 lp, float3 eye, float4x4 vp, float sz, float near_eq, float4 eye_clip) {
    float3 rel_pos = (float3(m[0][3], m[1][3], m[2][3]) - eye) + mul((float3x3)m, lp);
    float4 rel_clip = mul(vp, float4(rel_pos, 0.0));
    if (abs(sz) > 1e-6) return float4(rel_clip.x, rel_clip.y, (rel_clip.w - near_eq) * sz, rel_clip.w);
    return rel_clip + eye_clip;
}
struct VSIn { float3 pos : POSITION; float u : TEXCOORD0; uint2 nrm : NORMAL; float v : TEXCOORD1; uint col : COLOR0; };
struct VSOut { float4 pos : SV_Position; float3 wn : NORMAL; float4 cur_c : TEXCOORD0; float4 prev_c : TEXCOORD1; };
VSOut aux_vs(VSIn i) {
    VSOut o;
    o.cur_c = ProjectAuxCamRel(model, i.pos, camera_pos.xyz, view_proj, proj_depth_params.x, proj_depth_params.y, curr_eye_clip);
    o.prev_c = ProjectAuxCamRel(prev_model, i.pos, prev_camera_pos.xyz, prev_vp, proj_depth_params.z, proj_depth_params.w, prev_eye_clip);
    o.pos = o.cur_c;
    o.pos.xy += jitter_params.xy * o.cur_c.w;
    int nx = (int)(i.nrm.x << 16) >> 16; int ny = (int)i.nrm.x >> 16; int nz = (int)(i.nrm.y << 16) >> 16;
    o.wn = normalize(mul((float3x3)model, float3(nx, ny, nz) * (1.0 / 32767.0)) + float3(0,0,1e-5));
    return o;
}
struct PSOut { float4 nr : SV_Target0; float2 vel : SV_Target1; uint pick : SV_Target2; };
PSOut aux_ps(VSOut i) {
    PSOut o;
    o.nr = float4(i.wn * 0.5 + 0.5, 0.5);
    float2 cn = i.cur_c.xy / max(abs(i.cur_c.w), 1e-4);
    float2 pn = i.prev_c.xy / max(abs(i.prev_c.w), 1e-4);
    o.vel = (pn - cn) * float2(0.5, -0.5);
    o.pick = pick_info.x;
    return o;
}
)";
            std::vector<uint8_t> avs, aps;
            std::string aux_src = std::string("#pragma pack_matrix(column_major)\n") + kAuxMrtHlsl;
            if (CompileShaderCached(aux_src, "aux_vs", "vs_6_5", avs) &&
                CompileShaderCached(aux_src, "aux_ps", "ps_6_5", aps)) {
                auto d = MakeBaseGfxDesc();
                d.InputLayout = {pbrLayout, 5};
                d.VS = {avs.data(), avs.size()}; d.PS = {aps.data(), aps.size()};
                d.NumRenderTargets = 3;
                d.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                d.RTVFormats[1] = DXGI_FORMAT_R32G32_FLOAT;
                d.RTVFormats[2] = DXGI_FORMAT_R32_UINT;
                d.BlendState.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                d.BlendState.RenderTarget[2].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                d.DepthStencilState.DepthEnable = TRUE; d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
                d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
                CreateCachedGraphicsPSO("aux_mrt_pso", d, aux_mrt_pso_);
            }
        }
        if (need_skin && !aux_mrt_skin_pso_) {
            static const char* kAuxSkinHlsl = R"(
cbuffer FrameCB : register(b0) {
    float4x4 view_proj;
    float4x4 inv_vp;
    float4x4 prev_vp;
    float4x4 cascade_vp[3];
    float4   cascade_splits;
    float4   camera_pos;
    float4   sun_dir;
    float4   sun_color;
    float4   sky_color;
    float4   post_params;
    float4   scene_tint;
    float4   shadow_params;
    float4   jitter_params;
    float4   pad_lights_post[107];
    float4   prev_camera_pos;
    float4   proj_depth_params;
    float4   curr_eye_clip;
    float4   prev_eye_clip;
};
cbuffer DrawCB  : register(b1) { float4x4 model; };
cbuffer PickCB  : register(b16) { float4x4 prev_model; uint4 pick_info; };
static float4 ProjectAuxCamRel(float4x4 m, float3 lp, float3 eye, float4x4 vp, float sz, float near_eq, float4 eye_clip) {
    float3 rel_pos = (float3(m[0][3], m[1][3], m[2][3]) - eye) + mul((float3x3)m, lp);
    float4 rel_clip = mul(vp, float4(rel_pos, 0.0));
    if (abs(sz) > 1e-6) return float4(rel_clip.x, rel_clip.y, (rel_clip.w - near_eq) * sz, rel_clip.w);
    return rel_clip + eye_clip;
}
struct VSIn { float3 pos : POSITION; float u : TEXCOORD0; uint2 nrm : NORMAL; float v : TEXCOORD1; uint col : COLOR0; float3 prev_pos : POSITION1; };
struct VSOut { float4 pos : SV_Position; float3 wn : NORMAL; float4 cur_c : TEXCOORD0; float4 prev_c : TEXCOORD1; };
VSOut aux_skin_vs(VSIn i) {
    VSOut o;
    o.cur_c = ProjectAuxCamRel(model, i.pos, camera_pos.xyz, view_proj, proj_depth_params.x, proj_depth_params.y, curr_eye_clip);
    o.prev_c = ProjectAuxCamRel(prev_model, i.prev_pos, prev_camera_pos.xyz, prev_vp, proj_depth_params.z, proj_depth_params.w, prev_eye_clip);
    o.pos = o.cur_c;
    o.pos.xy += jitter_params.xy * o.cur_c.w;
    int nx = (int)(i.nrm.x << 16) >> 16; int ny = (int)i.nrm.x >> 16; int nz = (int)(i.nrm.y << 16) >> 16;
    o.wn = normalize(mul((float3x3)model, float3(nx, ny, nz) * (1.0 / 32767.0)) + float3(0,0,1e-5));
    return o;
}
struct PSOut { float4 nr : SV_Target0; float2 vel : SV_Target1; uint pick : SV_Target2; };
PSOut aux_skin_ps(VSOut i) {
    PSOut o;
    o.nr = float4(i.wn * 0.5 + 0.5, 0.5);
    float2 cn = i.cur_c.xy / max(abs(i.cur_c.w), 1e-4);
    float2 pn = i.prev_c.xy / max(abs(i.prev_c.w), 1e-4);
    o.vel = (pn - cn) * float2(0.5, -0.5);
    o.pick = pick_info.x;
    return o;
}
)";
            std::vector<uint8_t> asvs, asps;
            std::string as_src = std::string("#pragma pack_matrix(column_major)\n") + kAuxSkinHlsl;
            if (CompileShaderCached(as_src, "aux_skin_vs", "vs_6_5", asvs) &&
                CompileShaderCached(as_src, "aux_skin_ps", "ps_6_5", asps)) {
                D3D12_INPUT_ELEMENT_DESC pbrSkinLayout[] = {
                    {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                    {"TEXCOORD", 0, DXGI_FORMAT_R32_FLOAT,          0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                    {"NORMAL",   0, DXGI_FORMAT_R16G16B16A16_SNORM, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                    {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT,          0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                    {"COLOR",    0, DXGI_FORMAT_R8G8B8A8_UNORM,     0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                    {"POSITION", 1, DXGI_FORMAT_R32G32B32_FLOAT,    1,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                };
                auto d = MakeBaseGfxDesc();
                d.InputLayout = {pbrSkinLayout, 6};
                d.VS = {asvs.data(), asvs.size()}; d.PS = {asps.data(), asps.size()};
                d.NumRenderTargets = 3;
                d.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                d.RTVFormats[1] = DXGI_FORMAT_R32G32_FLOAT;
                d.RTVFormats[2] = DXGI_FORMAT_R32_UINT;
                d.BlendState.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                d.BlendState.RenderTarget[2].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                d.DepthStencilState.DepthEnable = TRUE; d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
                d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
                CreateCachedGraphicsPSO("aux_mrt_skin_pso", d, aux_mrt_skin_pso_);
            }
        }
    }

    void EnsureCloudsPipeline() {
        if (clouds_3d_pso_ || clouds_pipeline_attempted_ || !device_ || !post_root_sig_ || sky_vs_dxil_.empty() || hlsl_source_.empty()) return;
        clouds_pipeline_attempted_ = true;
        std::vector<uint8_t> psb;
        if (!CompileShaderCached(hlsl_source_, "clouds_3d_ps", "ps_6_5", psb, false)) return;
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = post_root_sig_.Get();
        d.VS = {sky_vs_dxil_.data(), sky_vs_dxil_.size()};
        d.PS = {psb.data(), psb.size()};
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        auto& rt = d.BlendState.RenderTarget[0];
        rt.BlendEnable = TRUE;
        rt.SrcBlend = D3D12_BLEND_SRC_ALPHA; rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA; rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ZERO; rt.DestBlendAlpha = D3D12_BLEND_ONE; rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        d.SampleMask = UINT_MAX;
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 1u;
        d.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.DSVFormat = DXGI_FORMAT_UNKNOWN;
        d.SampleDesc.Count = 1;
        d.DepthStencilState.DepthEnable = FALSE;
        CreateCachedGraphicsPSO("clouds_3d_ps", d, clouds_3d_pso_);
    }

    void EnsureMeshletPipelines() {
        if ((meshlet_cull_pso_ && (!SupportsMeshShaders() || meshlet_hw_pso_)) || meshlet_pipelines_attempted_ || !device_ || hlsl_source_.empty()) return;
        meshlet_pipelines_attempted_ = true;
        std::vector<std::pair<const char*, const char*>> jobs = {{"meshlet_cull_cs", "cs_6_5"}};
        if (SupportsMeshShaders()) {
            jobs.push_back({"meshlet_as", "as_6_5"});
            jobs.push_back({"meshlet_ms", "ms_6_5"});
        }
        PrecompileShadersParallel(hlsl_source_, jobs);
        {
            D3D12_ROOT_PARAMETER mp[5]{};
            mp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[0].Descriptor = {0, 0};
            mp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[1].Descriptor = {1, 0};
            mp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[2].Descriptor = {5, 0};
            mp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[3].Descriptor = {14, 0};
            mp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; mp[4].Descriptor = {5, 0};
            D3D12_ROOT_SIGNATURE_DESC mrs{5, mp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (meshlet_cull_rs_ || SerializeRootSig(mrs, meshlet_cull_rs_)) CreateComputePSO("meshlet_cull_cs", meshlet_cull_rs_.Get(), meshlet_cull_pso_);
        }
        if (SupportsMeshShaders()) {
            std::vector<uint8_t> asb, msb, pbrMrtB;
            ComPtr<ID3D12Device2> dev2;
            if (SUCCEEDED(device_.As(&dev2)) &&
                CompileShaderCached(hlsl_source_, "meshlet_as", "as_6_5", asb, false) &&
                CompileShaderCached(hlsl_source_, "meshlet_ms", "ms_6_5", msb, false) &&
                CompileShaderCached(hlsl_source_, "pbr_mrt_ps", visbuf_sm66_supported_ ? "ps_6_6" : "ps_6_5", pbrMrtB, false)) {
                D3D12_DESCRIPTOR_RANGE mr[13]{};
                mr[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[2] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[3] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[4] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 22, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[5] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 23, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[6] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 29, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[7] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 30, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[8] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 31, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[9] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 32, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[10] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[11] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 71, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                mr[12] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
                D3D12_ROOT_PARAMETER mp[31]{};
                mp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[0].Descriptor = {0, 0};
                mp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[1].Descriptor = {1, 0};
                mp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[2].Descriptor = {5, 0};
                mp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[3].Descriptor = {7, 0};
                mp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[4].Descriptor = {10, 0};
                mp[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[5].Descriptor = {11, 0};
                mp[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[6].Descriptor = {14, 0};
                mp[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[7].Descriptor = {27, 0};
                mp[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[8].Descriptor = {14, 0};
                mp[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[9].Descriptor = {15, 0};
                mp[10].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[10].Descriptor = {16, 0};
                mp[11].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[11].Descriptor = {17, 0};
                mp[12].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[12].Descriptor = {18, 0};
                mp[13].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[13].Descriptor = {63, 0};
                mp[14].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[14].Descriptor = {64, 0};
                for (int i = 0; i < 10; ++i) {
                    mp[15 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                    mp[15 + i].DescriptorTable = {1, &mr[i]};
                    mp[15 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
                }
                mp[25].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[25].Descriptor = {28, 0};
                mp[25].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
                mp[26].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[26].Descriptor = {37, 0};
                mp[26].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
                mp[27].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                mp[27].DescriptorTable = {1, &mr[10]};
                mp[27].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
                mp[28].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; mp[28].Descriptor = {65, 0};
                mp[28].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
                mp[29].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                mp[29].DescriptorTable = {1, &mr[11]};
                mp[29].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
                mp[30].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                mp[30].DescriptorTable = {1, &mr[12]};
                mp[30].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
                D3D12_STATIC_SAMPLER_DESC msamps[3]{};
                // Metal 3 parity (#145): MipLODBias = 0.0f so SampleBias(..., taa_mip_bias) applies -0.5 once (not -1.0!).
                msamps[0] = {D3D12_FILTER_ANISOTROPIC, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, 0.0f, 16, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0.0f, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_PIXEL};
                msamps[1] = {D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 1, 0, D3D12_SHADER_VISIBILITY_PIXEL};
                msamps[2] = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 2, 0, D3D12_SHADER_VISIBILITY_PIXEL};
                D3D12_ROOT_SIGNATURE_FLAGS mrs_flags = visbuf_sm66_supported_
                    ? D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED : D3D12_ROOT_SIGNATURE_FLAG_NONE;
                D3D12_ROOT_SIGNATURE_DESC mrs{31, mp, 3, msamps, mrs_flags};
                if (meshlet_hw_rs_ || SerializeRootSig(mrs, meshlet_hw_rs_)) {
                    struct alignas(void*) MeshStream {
                        alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE tRS = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE;
                        ID3D12RootSignature* rs = nullptr;
                        alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE tAS = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS;
                        D3D12_SHADER_BYTECODE as{};
                        alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE tMS = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS;
                        D3D12_SHADER_BYTECODE ms{};
                        alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE tPS = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS;
                        D3D12_SHADER_BYTECODE ps{};
                        alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE tRast = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER;
                        D3D12_RASTERIZER_DESC rast{};
                        alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE tDS = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL;
                        D3D12_DEPTH_STENCIL_DESC ds{};
                        alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE tBlend = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND;
                        D3D12_BLEND_DESC blend{};
                        alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE tRT = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS;
                        D3D12_RT_FORMAT_ARRAY rts{};
                        alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE tDSV = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT;
                        DXGI_FORMAT dsv = DXGI_FORMAT_D32_FLOAT;
                        alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE tSamp = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC;
                        DXGI_SAMPLE_DESC samp{1, 0};
                    } st{};
                    st.rs = meshlet_hw_rs_.Get();
                    st.as = {asb.data(), asb.size()};
                    st.ms = {msb.data(), msb.size()};
                    st.ps = {pbrMrtB.data(), pbrMrtB.size()};
                    st.rast.FillMode = D3D12_FILL_MODE_SOLID;
                    st.rast.CullMode = D3D12_CULL_MODE_NONE;
                    st.rast.DepthClipEnable = TRUE;
                    st.ds.DepthEnable = TRUE;
                    st.ds.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
                    st.ds.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
                    st.blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                    st.blend.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                    st.blend.RenderTarget[2].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                    st.blend.RenderTarget[3].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                    st.rts.NumRenderTargets = 4;
                    st.rts.RTFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                    st.rts.RTFormats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                    st.rts.RTFormats[2] = DXGI_FORMAT_R8G8B8A8_UNORM;
                    st.rts.RTFormats[3] = DXGI_FORMAT_R11G11B10_FLOAT;
                    D3D12_PIPELINE_STATE_STREAM_DESC psd{sizeof(st), &st};
                    if (FAILED(dev2->CreatePipelineState(&psd, IID_PPV_ARGS(&meshlet_hw_pso_)))) {
                        std::fprintf(stderr, "[DX12] meshlet_hw_pso create failed\n");
                    }
                }
            }
        }
    }

    void EnsureContactSheetPipeline() {
        if (contact_sheet_pso_ || contact_sheet_pipeline_attempted_ || !device_ || hlsl_source_.empty()) return;
        contact_sheet_pipeline_attempted_ = true;
        D3D12_STATIC_SAMPLER_DESC cs[2]{};
        cs[0] = {D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 1, 0, D3D12_SHADER_VISIBILITY_ALL};
        cs[1] = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 2, 0, D3D12_SHADER_VISIBILITY_ALL};
        D3D12_DESCRIPTOR_RANGE cr[5]{};
        cr[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 59, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        cr[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        cr[2] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        cr[3] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 10, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        cr[4] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 35, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_ROOT_PARAMETER cp[5]{};
        for (int i = 0; i < 5; ++i) { cp[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; cp[i].DescriptorTable = {1, &cr[i]}; }
        D3D12_ROOT_SIGNATURE_DESC crs{5, cp, 2, cs, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (contact_sheet_rs_ || SerializeRootSig(crs, contact_sheet_rs_)) CreateComputePSO("gbuffer_contact_sheet_cs", contact_sheet_rs_.Get(), contact_sheet_pso_);
    }

    void EnsureSparseSdfGiPipelines() {
        if ((sparse_gi_pso_ && sparse_atrous_pso_) || sparse_gi_pipelines_attempted_ || !device_ || hlsl_source_.empty()) return;
        sparse_gi_pipelines_attempted_ = true;
        PrecompileShadersParallel(hlsl_source_, {
            {"sparse_sdf_gi_cs", "cs_6_5"},
            {"sparse_gi_atrous_cs", "cs_6_5"},
        });
        D3D12_STATIC_SAMPLER_DESC cs[2]{};
        cs[0] = {D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 1, 0, D3D12_SHADER_VISIBILITY_ALL};
        cs[1] = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 2, 0, D3D12_SHADER_VISIBILITY_ALL};
        D3D12_DESCRIPTOR_RANGE sr[4]{};
        sr[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        sr[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        sr[2] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 50, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        sr[3] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 26, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_ROOT_PARAMETER sp[12]{};
        sp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; sp[0].Descriptor = {0, 0};
        sp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; sp[1].Descriptor = {22, 0};
        sp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; sp[2].Descriptor = {26, 0};
        sp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; sp[3].DescriptorTable = {1, &sr[0]};
        sp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; sp[4].DescriptorTable = {1, &sr[1]};
        for (int i = 0; i < 5; ++i) { sp[5 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; sp[5 + i].Descriptor = {45u + static_cast<UINT>(i), 0}; }
        sp[10].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; sp[10].DescriptorTable = {1, &sr[2]};
        sp[11].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; sp[11].DescriptorTable = {1, &sr[3]};
        D3D12_ROOT_SIGNATURE_DESC srs{12, sp, 2, cs, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (sparse_gi_rs_ || SerializeRootSig(srs, sparse_gi_rs_)) {
            CreateComputePSO("sparse_sdf_gi_cs", sparse_gi_rs_.Get(), sparse_gi_pso_);
            CreateComputePSO("sparse_gi_atrous_cs", sparse_gi_rs_.Get(), sparse_atrous_pso_);
        }
    }

    void EnsureFluid3DPipelines() {
        if ((fluid_inject_pso_ && fluid_comp_pso_) || fluid_pipelines_attempted_ || !device_ || hlsl_source_.empty()) return;
        fluid_pipelines_attempted_ = true;
        PrecompileShadersParallel(hlsl_source_, {
            {"fluid3d_inject_cs", "cs_6_5"},
            {"fluid3d_advect_cs", "cs_6_5"},
            {"fluid3d_divergence_cs", "cs_6_5"},
            {"fluid3d_jacobi_cs", "cs_6_5"},
            {"fluid3d_project_cs", "cs_6_5"},
            {"fluid3d_composite_ps", "ps_6_5"},
        });
        D3D12_STATIC_SAMPLER_DESC fs{D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 2, 0, D3D12_SHADER_VISIBILITY_ALL};
        D3D12_DESCRIPTOR_RANGE fr[8]{};
        for (int i = 0; i < 4; ++i) fr[i] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 38u + static_cast<UINT>(i), 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        for (int i = 0; i < 4; ++i) fr[4 + i] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 20u + static_cast<UINT>(i), 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_ROOT_PARAMETER fp[9]{};
        fp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; fp[0].Descriptor = {18, 0};
        for (int i = 0; i < 8; ++i) { fp[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; fp[1 + i].DescriptorTable = {1, &fr[i]}; }
        D3D12_ROOT_SIGNATURE_DESC frs{9, fp, 1, &fs, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (fluid_rs_ || SerializeRootSig(frs, fluid_rs_)) {
            CreateComputePSO("fluid3d_inject_cs", fluid_rs_.Get(), fluid_inject_pso_);
            CreateComputePSO("fluid3d_advect_cs", fluid_rs_.Get(), fluid_advect_pso_);
            CreateComputePSO("fluid3d_divergence_cs", fluid_rs_.Get(), fluid_div_pso_);
            CreateComputePSO("fluid3d_jacobi_cs", fluid_rs_.Get(), fluid_jacobi_pso_);
            CreateComputePSO("fluid3d_project_cs", fluid_rs_.Get(), fluid_project_pso_);
        }
        if (post_root_sig_ && !sky_vs_dxil_.empty()) {
            std::vector<uint8_t> psb;
            if (CompileShaderCached(hlsl_source_, "fluid3d_composite_ps", "ps_6_5", psb, false)) {
                D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
                d.pRootSignature = post_root_sig_.Get();
                d.VS = {sky_vs_dxil_.data(), sky_vs_dxil_.size()};
                d.PS = {psb.data(), psb.size()};
                d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
                d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
                d.RasterizerState.DepthClipEnable = TRUE;
                d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                auto& rt = d.BlendState.RenderTarget[0];
                rt.BlendEnable = TRUE;
                rt.SrcBlend = D3D12_BLEND_SRC_ALPHA; rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA; rt.BlendOp = D3D12_BLEND_OP_ADD;
                rt.SrcBlendAlpha = D3D12_BLEND_ZERO; rt.DestBlendAlpha = D3D12_BLEND_ONE; rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                d.SampleMask = UINT_MAX;
                d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
                d.NumRenderTargets = 1u;
                d.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                d.DSVFormat = DXGI_FORMAT_UNKNOWN;
                d.SampleDesc.Count = 1;
                d.DepthStencilState.DepthEnable = FALSE;
                CreateCachedGraphicsPSO("fluid3d_composite_ps", d, fluid_comp_pso_);
            }
        }
    }

    void EnsureSdfGiPipeline() {
        if (sdf_gi_pso_ || sdf_gi_pipelines_attempted_ || !device_ || hlsl_source_.empty()) return;
        sdf_gi_pipelines_attempted_ = true;
        D3D12_STATIC_SAMPLER_DESC ss[2]{};
        ss[0] = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_ALL};
        ss[1] = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 2, 0, D3D12_SHADER_VISIBILITY_ALL};
        D3D12_DESCRIPTOR_RANGE t12r{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 12, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_DESCRIPTOR_RANGE u47r{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 4, 47, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_ROOT_PARAMETER sp[5]{};
        sp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; sp[0].Descriptor = {0, 0};
        sp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; sp[1].Descriptor = {4, 0};
        sp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; sp[2].DescriptorTable = {1, &t12r};
        sp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; sp[3].Descriptor = {4, 0};
        sp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; sp[4].DescriptorTable = {1, &u47r};
        D3D12_ROOT_SIGNATURE_DESC srs{5, sp, 2, ss, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (sdf_gi_rs_ || SerializeRootSig(srs, sdf_gi_rs_)) CreateComputePSO("sdf_gi_probe_trace_cs", sdf_gi_rs_.Get(), sdf_gi_pso_);
    }

    // Issue #146: Lazy PSO helpers for non-default paths (removed from startup CreatePipelines!)
    void EnsureLdrFallbackPipelines() {
        if ((sky_pso_ && pbr_opaque_pso_ && pbr_instanced_pso_ && pbr_translucent_pso_) ||
            ldr_fallback_pipelines_attempted_ || !device_ || !gfx_root_sig_ || hlsl_source_.empty()) return;
        ldr_fallback_pipelines_attempted_ = true;
        PrecompileShadersParallel(hlsl_source_, {
            {"sky_atmosphere_ps", "ps_6_5"},
            {"pbr_ps", "ps_6_5"},
        });
        std::vector<uint8_t> skyPS, pbrPS, pbrInstVS;
        if (!CompileShaderCached(hlsl_source_, "sky_atmosphere_ps", "ps_6_5", skyPS) ||
            !CompileShaderCached(hlsl_source_, "pbr_ps", "ps_6_5", pbrPS) ||
            !CompileShaderCached(hlsl_source_, "pbr_instanced_vs", "vs_6_5", pbrInstVS)) {
            return;
        }
        {
            auto d = MakeBaseGfxDesc();
            d.VS = {sky_vs_dxil_.data(), sky_vs_dxil_.size()};
            d.PS = {skyPS.data(), skyPS.size()};
            d.DepthStencilState.DepthEnable = FALSE;
            CreateCachedGraphicsPSO("sky_pso", d, sky_pso_);
        }
        D3D12_INPUT_ELEMENT_DESC pbrLayout[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32_FLOAT,          0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"NORMAL",   0, DXGI_FORMAT_R16G16B16A16_SNORM, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT,          0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR",    0, DXGI_FORMAT_R8G8B8A8_UNORM,     0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        auto d = MakeBaseGfxDesc();
        d.InputLayout = {pbrLayout, 5};
        d.VS = {pbr_vs_dxil_.data(), pbr_vs_dxil_.size()};
        d.PS = {pbrPS.data(), pbrPS.size()};
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        CreateCachedGraphicsPSO("pbr_opaque_pso", d, pbr_opaque_pso_);
        auto di = d;
        di.VS = {pbrInstVS.data(), pbrInstVS.size()};
        CreateCachedGraphicsPSO("pbr_instanced_pso", di, pbr_instanced_pso_);
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        EnableAlphaBlendDesc(d);
        CreateCachedGraphicsPSO("pbr_translucent_pso", d, pbr_translucent_pso_);
    }

    void EnsurePointShadowPipelines() {
        if ((point_shadow_pso_ && point_shadow_masked_pso_) || point_shadow_pipelines_attempted_ ||
            !device_ || !gfx_root_sig_ || hlsl_source_.empty()) return;
        point_shadow_pipelines_attempted_ = true;
        PrecompileShadersParallel(hlsl_source_, {
            {"point_shadow_vs", "vs_6_5"},
            {"point_shadow_masked_vs", "vs_6_5"},
            {"shadow_masked_ps", "ps_6_5"},
        });
        std::vector<uint8_t> ptShadowVS, ptShadowMaskVS, shadowMaskPS;
        (void)CompileShaderCached(hlsl_source_, "point_shadow_vs", "vs_6_5", ptShadowVS, false);
        (void)CompileShaderCached(hlsl_source_, "point_shadow_masked_vs", "vs_6_5", ptShadowMaskVS, false);
        (void)CompileShaderCached(hlsl_source_, "shadow_masked_ps", "ps_6_5", shadowMaskPS, false);
        if (!ptShadowVS.empty()) {
            D3D12_INPUT_ELEMENT_DESC shadowLayout[] = {
                {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            };
            auto dp = MakeBaseGfxDesc();
            dp.InputLayout = {shadowLayout, 1};
            dp.VS = {ptShadowVS.data(), ptShadowVS.size()};
            dp.PS = {nullptr, 0};
            dp.NumRenderTargets = 0; dp.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
            dp.RasterizerState.DepthBias = 2;
            dp.RasterizerState.SlopeScaledDepthBias = 1.6f;
            dp.RasterizerState.DepthBiasClamp = 0.002f;
            dp.DepthStencilState.DepthEnable = TRUE;
            dp.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            dp.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            CreateCachedGraphicsPSO("point_shadow_pso", dp, point_shadow_pso_);
        }
        if (!ptShadowMaskVS.empty() && !shadowMaskPS.empty()) {
            D3D12_INPUT_ELEMENT_DESC pbrLayout[] = {
                {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"TEXCOORD", 0, DXGI_FORMAT_R32_FLOAT,          0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"NORMAL",   0, DXGI_FORMAT_R16G16B16A16_SNORM, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT,          0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"COLOR",    0, DXGI_FORMAT_R8G8B8A8_UNORM,     0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            };
            auto dp = MakeBaseGfxDesc();
            dp.InputLayout = {pbrLayout, 5};
            dp.VS = {ptShadowMaskVS.data(), ptShadowMaskVS.size()};
            dp.PS = {shadowMaskPS.data(), shadowMaskPS.size()};
            dp.NumRenderTargets = 0; dp.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
            dp.RasterizerState.DepthBias = 2;
            dp.RasterizerState.SlopeScaledDepthBias = 1.6f;
            dp.RasterizerState.DepthBiasClamp = 0.002f;
            dp.DepthStencilState.DepthEnable = TRUE;
            dp.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            dp.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            CreateCachedGraphicsPSO("point_shadow_masked_pso", dp, point_shadow_masked_pso_);
        }
    }

    void EnsureFroxelPipelines() {
        if ((froxel_inject_pso_ && froxel_integrate_pso_) || froxel_pipelines_attempted_ || !device_ || hlsl_source_.empty()) return;
        froxel_pipelines_attempted_ = true;
        PrecompileShadersParallel(hlsl_source_, {
            {"volumetric_fog_inject_cs", "cs_6_5"},
            {"volumetric_fog_integrate_cs", "cs_6_5"},
        });
        D3D12_DESCRIPTOR_RANGE t19r{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 19, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_DESCRIPTOR_RANGE u8r{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 8, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_DESCRIPTOR_RANGE u9r{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 9, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_DESCRIPTOR_RANGE t1r{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_ROOT_PARAMETER p[5]{};
        p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[0].Descriptor = {0, 0};
        p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[1].DescriptorTable = {1, &t19r};
        p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[2].DescriptorTable = {1, &u8r};
        p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[3].DescriptorTable = {1, &u9r};
        p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[4].DescriptorTable = {1, &t1r};
        D3D12_STATIC_SAMPLER_DESC fsamp{};
        fsamp.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
        fsamp.AddressU = fsamp.AddressV = fsamp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        fsamp.MaxAnisotropy = 1;
        fsamp.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        fsamp.MaxLOD = D3D12_FLOAT32_MAX;
        fsamp.ShaderRegister = 1; fsamp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rs{5, p, 1, &fsamp, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (froxel_rs_ || SerializeRootSig(rs, froxel_rs_)) {
            CreateComputePSO("volumetric_fog_inject_cs", froxel_rs_.Get(), froxel_inject_pso_);
            CreateComputePSO("volumetric_fog_integrate_cs", froxel_rs_.Get(), froxel_integrate_pso_);
        }
    }

    void EnsureVsmMarkPipeline() {
        if (vsm_mark_pso_ || vsm_mark_pipeline_attempted_ || !device_ || hlsl_source_.empty()) return;
        vsm_mark_pipeline_attempted_ = true;
        D3D12_DESCRIPTOR_RANGE t7r{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_ROOT_PARAMETER vp[4]{};
        vp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; vp[0].Descriptor = {0, 0};
        vp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; vp[1].Descriptor = {7, 0};
        vp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; vp[2].DescriptorTable = {1, &t7r};
        vp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; vp[3].Descriptor = {11, 0};
        D3D12_ROOT_SIGNATURE_DESC vrs{4, vp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        if (vsm_mark_rs_ || SerializeRootSig(vrs, vsm_mark_rs_)) {
            CreateComputePSO("vsm_mark_pages_cs", vsm_mark_rs_.Get(), vsm_mark_pso_);
        }
    }

    void EnsureRtBasicPipeline() {
        if (rt_basic_pso_ || rt_basic_pipeline_attempted_ || !device_ || !rt_rs_ || hlsl_source_.empty()) return;
        rt_basic_pipeline_attempted_ = true;
        CreateComputePSO("rt_shadows_reflections_gi_cs", rt_rs_.Get(), rt_basic_pso_);
    }

    bool CreatePipelines() {
        if (hlsl_source_.empty()) return false;

        // Issue #146: Precompile ONLY core HDR-MRT rendering shaders at startup!
        // Non-core shaders (LDR fallback, point shadows, Froxels, VSM mark, RT basic, Meshlet, VisBuf, Cloth, Hair,
        // Ocean, Fluid, SparseGI, SDF GI, Particles, ContactSheet, Decal, Substrate/WPO) compile lazily on first use.
        const char* pbr_ps_prof = visbuf_sm66_supported_ ? "ps_6_6" : "ps_6_5";
        const char* rt_cs_prof  = visbuf_sm66_supported_ ? "cs_6_6" : "cs_6_5";
        PrecompileShadersParallel(hlsl_source_, {
            {"skin_and_morph_cs", "cs_6_5"},
            {"sky_atmosphere_vs", "vs_6_5"},
            {"shadow_vs", "vs_6_5"},
            {"shadow_masked_vs", "vs_6_5"},
            {"shadow_masked_ps", "ps_6_5"},
            {"pbr_vs", "vs_6_5"},
            {"pbr_instanced_vs", "vs_6_5"},
            {"hud_vs", "vs_6_5"},
            {"hud_ps", "ps_6_5"},
            {"generate_brdf_lut_cs", "cs_6_5"},
            {"bake_sky_cubemap_mip0_cs", "cs_6_5"},
            {"sky_transmittance_lut_cs", "cs_6_5"},
            {"sky_multiscatter_lut_cs", "cs_6_5"},
            {"sky_aerial_lut_cs", "cs_6_5"},
            {"prefilter_ibl_cubemap_cs", "cs_6_5"},
            {"auto_exposure_histogram_cs", "cs_6_5"},
            {"auto_exposure_adapt_cs", "cs_6_5"},
            {"hiz_build_mip0_cs", "cs_6_5"},
            {"hiz_downsample_cs", "cs_6_5"},
            {"sky_atmosphere_mrt_ps", "ps_6_5"},
            {"pbr_mrt_ps", pbr_ps_prof},
            {"pbr_mrt_opaque_ps", pbr_ps_prof},
            {"gtao_ps", "ps_6_5"},
            {"gtao_blur_ps", "ps_6_5"},
            {"viogi_composite_ps", pbr_ps_prof},
            {"bloom_threshold_ps", "ps_6_5"},
            {"bloom_down_ps", "ps_6_5"},
            {"bloom_up_ps", "ps_6_5"},
            {"taa_tonemap_mrt_ps", "ps_6_5"},
            {"rt_multi_bounce_gi_cs", rt_cs_prof},
            {"rt_refl_ao_cs", rt_cs_prof},
            {"rt_restir_temporal_cs", "cs_6_5"},
            {"rt_restir_spatial_cs", "cs_6_5"},
            {"rt_svgf_temporal_cs", "cs_6_5"},
            {"rt_svgf_atrous_cs", "cs_6_5"},
            {"rt_refl_ao_denoise_cs", "cs_6_5"},
            {"rt_copy_gbuffer_history_cs", "cs_6_5"},
            {"clustered_light_cull_cs", "cs_6_5"},
        });

        // Stable-address DXIL storage + parallel core PSO build queue (ID3D12Device::Create*PipelineState is thread-safe!)
        std::deque<std::vector<uint8_t>> dxil_keep;
        struct PsoBuildJobDX12 {
            bool is_compute = false;
            bool required = false;
            const char* name = nullptr;
            D3D12_GRAPHICS_PIPELINE_STATE_DESC gfx_desc{};
            D3D12_COMPUTE_PIPELINE_STATE_DESC cs_desc{};
            ComPtr<ID3D12PipelineState>* out_pso = nullptr;
        };
        std::vector<PsoBuildJobDX12> pso_jobs;
        pso_jobs.reserve(40u);

        auto queueComputePso = [&](const char* entry, ID3D12RootSignature* rs, ComPtr<ID3D12PipelineState>& out,
                                   const char* target = "cs_6_5", bool required = false) -> bool {
            std::vector<uint8_t> dxil;
            if (!CompileShaderCached(hlsl_source_, entry, target, dxil, false) || dxil.empty()) {
                std::fprintf(stderr, "[DX12] compute shader compile failed: %s\n", entry);
                return !required;
            }
            dxil_keep.push_back(std::move(dxil));
            PsoBuildJobDX12 job{};
            job.is_compute = true;
            job.required = required;
            job.name = entry;
            job.cs_desc.pRootSignature = rs;
            job.cs_desc.CS = {dxil_keep.back().data(), dxil_keep.back().size()};
            job.out_pso = std::addressof(out);
            pso_jobs.push_back(job);
            return true;
        };
        auto queueGfxPso = [&](const char* name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc,
                               ComPtr<ID3D12PipelineState>& out, bool required = false) {
            PsoBuildJobDX12 job{};
            job.is_compute = false;
            job.required = required;
            job.name = name;
            job.gfx_desc = desc;
            job.out_pso = std::addressof(out);
            pso_jobs.push_back(job);
        };

        // 1. Skinning compute RS & PSO (b15, t0..t2, u0)
        {
            D3D12_ROOT_PARAMETER p[5]{};
            p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants = {15, 0, 4};
            p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[1].Descriptor = {0, 0};
            p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[2].Descriptor = {1, 0};
            p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[3].Descriptor = {2, 0};
            p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[4].Descriptor = {0, 0};
            D3D12_ROOT_SIGNATURE_DESC rs{5, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (!SerializeRootSig(rs, compute_skin_rs_)) return false;
            if (!queueComputePso("skin_and_morph_cs", compute_skin_rs_.Get(), skin_pso_, "cs_6_5", true)) return false;
        }

        // 7. Graphics Root Signature (b0, b1, b2, b3, b6, b7, b10, b11, b12, b14, b16, b27, t0..t5, t7, t18, t20..t23, t29..t36, t63..t65, t71..t73, s0..s2) = 56 DW <= 64 DW
        {
            D3D12_DESCRIPTOR_RANGE srvRanges[16]{};
            srvRanges[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t0
            srvRanges[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t1
            srvRanges[2] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t2
            srvRanges[3] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t3
            srvRanges[4] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 29, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t29
            srvRanges[5] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 30, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t30
            srvRanges[6] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 36, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t36
            srvRanges[7] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t7
            srvRanges[8] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 31, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t31
            srvRanges[9] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 32, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t32..t35
            srvRanges[10] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 20, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t20
            srvRanges[11] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 21, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t21
            srvRanges[12] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 22, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t22
            srvRanges[13] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 23, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t23
            srvRanges[14] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t5 (g_hdr_tex for refract)
            srvRanges[15] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 71, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t71..t73 (Hillaire Sky LUTs)

            D3D12_ROOT_PARAMETER gparams[35]{};
            gparams[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[0].Descriptor = {0, 0};
            gparams[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[1].Descriptor = {1, 0};
            gparams[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; gparams[2].Constants = {2, 0, 4};
            gparams[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
            for (UINT i = 0; i < 4; ++i) {
                gparams[3 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                gparams[3 + i].DescriptorTable = {1, &srvRanges[i]};
                gparams[3 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            }
            gparams[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; gparams[7].Descriptor = {4, 0};
            gparams[7].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
            gparams[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            gparams[8].DescriptorTable = {1, &srvRanges[4]};
            gparams[8].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            gparams[9].DescriptorTable = {1, &srvRanges[5]};
            gparams[9].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[10].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[10].Descriptor = {16, 0};
            gparams[11].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            gparams[11].DescriptorTable = {1, &srvRanges[6]};
            gparams[11].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[12].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[12].Descriptor = {10, 0};
            gparams[12].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[13].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[13].Descriptor = {11, 0};
            gparams[13].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[14].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            gparams[14].DescriptorTable = {1, &srvRanges[7]};
            gparams[14].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[15].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            gparams[15].DescriptorTable = {1, &srvRanges[8]};
            gparams[15].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[16].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            gparams[16].DescriptorTable = {1, &srvRanges[9]};
            gparams[16].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[17].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[17].Descriptor = {12, 0};
            gparams[17].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
            gparams[18].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[18].Descriptor = {14, 0};
            gparams[18].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            for (UINT i = 0; i < 4; ++i) {
                gparams[19 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                gparams[19 + i].DescriptorTable = {1, &srvRanges[10 + i]};
                gparams[19 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            }
            gparams[23].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[23].Descriptor = {3, 0};
            gparams[23].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[24].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[24].Descriptor = {6, 0}; // b6 SubstrateWpoCB
            gparams[25].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[25].Descriptor = {7, 0}; // b7 VsmClipmapCB
            gparams[25].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[26].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; gparams[26].Descriptor = {27, 0}; // b27 ClusterInfoCB
            gparams[26].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[27].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            gparams[27].DescriptorTable = {1, &srvRanges[14]}; // t5
            gparams[27].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[28].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; gparams[28].Descriptor = {18, 0}; // t18
            gparams[28].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[29].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; gparams[29].Descriptor = {63, 0}; // t63
            gparams[29].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[30].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; gparams[30].Descriptor = {64, 0}; // t64
            gparams[30].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[31].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; gparams[31].Descriptor = {28, 0}; // t28 g_rt_tlas
            gparams[31].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[32].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; gparams[32].Descriptor = {37, 0}; // t37 g_rt_inst_meta
            gparams[32].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[33].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; gparams[33].Descriptor = {65, 0}; // t65 g_rt_inst_geom
            gparams[33].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            gparams[34].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            gparams[34].DescriptorTable = {1, &srvRanges[15]}; // t71..t73 Hillaire Sky LUTs
            gparams[34].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

            // Issue #145 CRITICAL FIX: ALL static samplers MUST set MaxLOD = D3D12_FLOAT32_MAX & ComparisonFunc = NEVER!
            // Previously samps[2] (g_clamp_linear_samp) had MaxLOD = 0.0f, clamping g_sky_ibl_cubemap diffuse/rough mips to mip 0!
            D3D12_STATIC_SAMPLER_DESC samps[3]{};
            samps[0].Filter = D3D12_FILTER_ANISOTROPIC;
            samps[0].AddressU = samps[0].AddressV = samps[0].AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
            // Metal 3 parity (#145): MipLODBias = 0.0f so SampleBias(..., taa_mip_bias) applies -0.5 once (not -1.0!).
            samps[0].MipLODBias = 0.0f;
            samps[0].MaxAnisotropy = 16;
            samps[0].ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            samps[0].MinLOD = 0.0f;
            samps[0].MaxLOD = D3D12_FLOAT32_MAX;
            samps[0].ShaderRegister = 0; samps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

            samps[1].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
            samps[1].AddressU = samps[1].AddressV = samps[1].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            samps[1].MaxAnisotropy = 1;
            samps[1].ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            samps[1].MinLOD = 0.0f;
            samps[1].MaxLOD = D3D12_FLOAT32_MAX;
            samps[1].ShaderRegister = 1; samps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

            samps[2].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            samps[2].AddressU = samps[2].AddressV = samps[2].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            samps[2].MaxAnisotropy = 1;
            samps[2].ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            samps[2].MinLOD = 0.0f;
            samps[2].MaxLOD = D3D12_FLOAT32_MAX;
            samps[2].ShaderRegister = 2; samps[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

            D3D12_ROOT_SIGNATURE_FLAGS grs_flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
            if (visbuf_sm66_supported_) grs_flags |= D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
            D3D12_ROOT_SIGNATURE_DESC grs{35, gparams, 3, samps, grs_flags};
            if (!SerializeRootSig(grs, gfx_root_sig_)) return false;
        }

        std::vector<uint8_t> skyVS, shadowVS, shadowMaskVS, shadowMaskPS, pbrVS, pbrInstVS, hudVS, hudPS;
        if (!CompileShaderCached(hlsl_source_, "sky_atmosphere_vs", "vs_6_5", skyVS) ||
            !CompileShaderCached(hlsl_source_, "shadow_vs", "vs_6_5", shadowVS) ||
            !CompileShaderCached(hlsl_source_, "pbr_vs", "vs_6_5", pbrVS) ||
            !CompileShaderCached(hlsl_source_, "pbr_instanced_vs", "vs_6_5", pbrInstVS) ||
            !CompileShaderCached(hlsl_source_, "hud_vs", "vs_6_5", hudVS) ||
            !CompileShaderCached(hlsl_source_, "hud_ps", "ps_6_5", hudPS)) {
            return false;
        }
        sky_vs_dxil_ = skyVS;
        pbr_vs_dxil_ = pbrVS;
        (void)CompileShaderCached(hlsl_source_, "shadow_masked_vs", "vs_6_5", shadowMaskVS, false);
        (void)CompileShaderCached(hlsl_source_, "shadow_masked_ps", "ps_6_5", shadowMaskPS, false);

        auto makeBase = [&]() { return MakeBaseGfxDesc(); };
        auto enableBlend = [](D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) { EnableAlphaBlendDesc(d); };

        static const D3D12_INPUT_ELEMENT_DESC shadowLayout[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        static const D3D12_INPUT_ELEMENT_DESC pbrLayout[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32_FLOAT,          0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"NORMAL",   0, DXGI_FORMAT_R16G16B16A16_SNORM, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT,          0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR",    0, DXGI_FORMAT_R8G8B8A8_UNORM,     0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        static const D3D12_INPUT_ELEMENT_DESC hudLayout[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT,       0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0,  8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_UINT,           0, 32, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };

        {
            auto d = makeBase();
            d.InputLayout = {shadowLayout, 1}; d.VS = {shadowVS.data(), shadowVS.size()}; d.PS = {nullptr, 0};
            d.NumRenderTargets = 0; d.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
            d.RasterizerState.DepthBias = 2;
            d.RasterizerState.SlopeScaledDepthBias = 1.6f;
            d.RasterizerState.DepthBiasClamp = 0.002f;
            d.DepthStencilState.DepthEnable = TRUE; d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            queueGfxPso("shadow_pso", d, shadow_pso_, true);
        }
        if (!shadowMaskVS.empty() && !shadowMaskPS.empty()) {
            auto d = makeBase();
            d.InputLayout = {pbrLayout, 5};
            d.VS = {shadowMaskVS.data(), shadowMaskVS.size()};
            d.PS = {shadowMaskPS.data(), shadowMaskPS.size()};
            d.NumRenderTargets = 0; d.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
            d.RasterizerState.DepthBias = 2;
            d.RasterizerState.SlopeScaledDepthBias = 1.6f;
            d.RasterizerState.DepthBiasClamp = 0.002f;
            d.DepthStencilState.DepthEnable = TRUE; d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            queueGfxPso("shadow_masked_pso", d, shadow_masked_pso_);
        }
        {
            auto d = makeBase();
            d.InputLayout = {hudLayout, 4}; d.VS = {hudVS.data(), hudVS.size()}; d.PS = {hudPS.data(), hudPS.size()};
            d.DepthStencilState.DepthEnable = FALSE;
            enableBlend(d);
            queueGfxPso("hud_pso", d, hud_pso_, true);
        }

        // 8. Real GPU Compute RS & PSOs: BRDF LUT, Sky IBL Prefilter, Sky Atmosphere LUTs, Auto-Exposure, Hi-Z
        {
            D3D12_DESCRIPTOR_RANGE u16r{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 16, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_ROOT_PARAMETER p[1]{};
            p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[0].DescriptorTable = {1, &u16r};
            D3D12_ROOT_SIGNATURE_DESC rs{1, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rs, brdf_lut_rs_)) {
                queueComputePso("generate_brdf_lut_cs", brdf_lut_rs_.Get(), brdf_lut_pso_);
            }
        }
        {
            D3D12_DESCRIPTOR_RANGE sr{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 29, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_DESCRIPTOR_RANGE ur{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 17, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_DESCRIPTOR_RANGE ar{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 71, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_ROOT_PARAMETER p[5]{};
            p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[0].Descriptor = {0, 0};
            p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[1].Descriptor = {13, 0};
            p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[2].DescriptorTable = {1, &sr};
            p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[3].DescriptorTable = {1, &ur};
            p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[4].DescriptorTable = {1, &ar};
            D3D12_STATIC_SAMPLER_DESC samps[2]{};
            samps[0].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            samps[0].AddressU = samps[0].AddressV = samps[0].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            samps[0].MaxAnisotropy = 1;
            samps[0].ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            samps[0].MinLOD = 0.0f;
            samps[0].MaxLOD = D3D12_FLOAT32_MAX;
            samps[0].ShaderRegister = 0; samps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            samps[1] = samps[0]; samps[1].ShaderRegister = 2;
            D3D12_ROOT_SIGNATURE_DESC rs{5, p, 2, samps, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rs, sky_ibl_rs_)) {
                queueComputePso("bake_sky_cubemap_mip0_cs", sky_ibl_rs_.Get(), sky_bake_pso_);
                queueComputePso("prefilter_ibl_cubemap_cs", sky_ibl_rs_.Get(), sky_prefilter_pso_);
            }
        }
        // Phase 2: Precomputed Hillaire 2020 Sky Atmosphere LUT compute RS & PSOs
        {
            D3D12_DESCRIPTOR_RANGE r_t71{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 71, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_DESCRIPTOR_RANGE r_t72{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 72, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_DESCRIPTOR_RANGE r_u44{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 44, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_DESCRIPTOR_RANGE r_u45{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 45, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_DESCRIPTOR_RANGE r_u46{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 46, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_ROOT_PARAMETER p[6]{};
            p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[0].Descriptor = {0, 0};
            p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[1].DescriptorTable = {1, &r_t71};
            p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[2].DescriptorTable = {1, &r_t72};
            p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[3].DescriptorTable = {1, &r_u44};
            p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[4].DescriptorTable = {1, &r_u45};
            p[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[5].DescriptorTable = {1, &r_u46};
            D3D12_STATIC_SAMPLER_DESC samp{};
            samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            samp.AddressU = samp.AddressV = samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            samp.MaxAnisotropy = 1;
            samp.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            samp.MinLOD = 0.0f;
            samp.MaxLOD = D3D12_FLOAT32_MAX;
            samp.ShaderRegister = 2; samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC rs{6, p, 1, &samp, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rs, sky_atmo_rs_)) {
                queueComputePso("sky_transmittance_lut_cs", sky_atmo_rs_.Get(), sky_trans_pso_);
                queueComputePso("sky_multiscatter_lut_cs", sky_atmo_rs_.Get(), sky_ms_pso_);
                queueComputePso("sky_aerial_lut_cs", sky_atmo_rs_.Get(), sky_aerial_pso_);
            }
        }
        {
            D3D12_DESCRIPTOR_RANGE t5r{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_DESCRIPTOR_RANGE t6r{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_ROOT_PARAMETER p[5]{};
            p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[0].Descriptor = {0, 0};
            p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[1].DescriptorTable = {1, &t5r};
            p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[2].DescriptorTable = {1, &t6r};
            p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[3].Descriptor = {1, 0};
            p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[4].Descriptor = {2, 0};
            D3D12_ROOT_SIGNATURE_DESC rs{5, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rs, auto_exp_rs_)) {
                queueComputePso("auto_exposure_histogram_cs", auto_exp_rs_.Get(), ae_hist_pso_);
                queueComputePso("auto_exposure_adapt_cs", auto_exp_rs_.Get(), ae_adapt_pso_);
            }
        }
        {
            D3D12_DESCRIPTOR_RANGE t7r{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_DESCRIPTOR_RANGE t13r{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 13, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_DESCRIPTOR_RANGE u3r{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 3, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_ROOT_PARAMETER p[3]{};
            p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[0].DescriptorTable = {1, &t7r};
            p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[1].DescriptorTable = {1, &t13r};
            p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[2].DescriptorTable = {1, &u3r};
            D3D12_ROOT_SIGNATURE_DESC rs{3, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rs, hiz_rs_)) {
                queueComputePso("hiz_build_mip0_cs", hiz_rs_.Get(), hiz_mip0_pso_);
                queueComputePso("hiz_downsample_cs", hiz_rs_.Get(), hiz_down_pso_);
            }
        }

        // 9. HDR MRT Geometry PSOs + Fullscreen Post-Processing RS & PSOs (CLAMP samplers + MaxLOD = FLOAT32_MAX!)
        {
            std::vector<uint8_t> skyMrtPS, pbrMrtPS, pbrMrtOpaquePS;
            if (CompileShaderCached(hlsl_source_, "sky_atmosphere_mrt_ps", "ps_6_5", skyMrtPS, false) &&
                CompileShaderCached(hlsl_source_, "pbr_mrt_ps", pbr_ps_prof, pbrMrtPS, false)) {
                const bool has_early_z_ps = CompileShaderCached(hlsl_source_, "pbr_mrt_opaque_ps", pbr_ps_prof, pbrMrtOpaquePS, false);
                dxil_keep.push_back(std::move(skyMrtPS));
                const auto& skyMrtRef = dxil_keep.back();
                dxil_keep.push_back(std::move(pbrMrtPS));
                const auto& pbrMrtRef = dxil_keep.back();
                const std::vector<uint8_t>* pbrMrtOpqPtr = nullptr;
                if (has_early_z_ps && !pbrMrtOpaquePS.empty()) {
                    dxil_keep.push_back(std::move(pbrMrtOpaquePS));
                    pbrMrtOpqPtr = &dxil_keep.back();
                }

                auto dm = makeBase();
                dm.NumRenderTargets = 4;
                dm.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                dm.RTVFormats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                dm.RTVFormats[2] = DXGI_FORMAT_R8G8B8A8_UNORM;
                dm.RTVFormats[3] = DXGI_FORMAT_R11G11B10_FLOAT;
                dm.BlendState.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                dm.BlendState.RenderTarget[2].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                dm.BlendState.RenderTarget[3].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                dm.VS = {skyVS.data(), skyVS.size()}; dm.PS = {skyMrtRef.data(), skyMrtRef.size()};
                dm.DepthStencilState.DepthEnable = FALSE;
                queueGfxPso("sky_mrt_pso", dm, sky_mrt_pso_);

                auto dp = dm;
                dp.InputLayout = {pbrLayout, 5};
                dp.VS = {pbrVS.data(), pbrVS.size()};
                dp.PS = {pbrMrtRef.data(), pbrMrtRef.size()};
                dp.DepthStencilState.DepthEnable = TRUE;
                dp.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
                dp.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
                queueGfxPso("pbr_mrt_masked_pso", dp, pbr_mrt_masked_pso_);

                auto dp_ez = dp;
                if (pbrMrtOpqPtr) dp_ez.PS = {pbrMrtOpqPtr->data(), pbrMrtOpqPtr->size()};
                queueGfxPso("pbr_mrt_opaque_pso", dp_ez, pbr_mrt_opaque_pso_);

                auto dpi_m = dp;
                dpi_m.VS = {pbrInstVS.data(), pbrInstVS.size()};
                queueGfxPso("pbr_mrt_instanced_masked_pso", dpi_m, pbr_mrt_instanced_masked_pso_);

                auto dpi = dp_ez;
                dpi.VS = {pbrInstVS.data(), pbrInstVS.size()};
                queueGfxPso("pbr_mrt_instanced_pso", dpi, pbr_mrt_instanced_pso_);

                auto dpt = dp;
                dpt.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
                dpt.BlendState.RenderTarget[1].RenderTargetWriteMask = 0; // preserve opaque normals under glass/water
                dpt.BlendState.RenderTarget[2].RenderTargetWriteMask = 0; // preserve opaque albedo/metal under glass/water
                dpt.BlendState.RenderTarget[3].RenderTargetWriteMask = 0; // preserve opaque sun_direct under glass/water
                enableBlend(dpt);
                queueGfxPso("pbr_mrt_translucent_pso", dpt, pbr_mrt_translucent_pso_);
            } else {
                std::fprintf(stderr, "[DX12] HDR MRT shaders failed to compile\n");
            }

            D3D12_DESCRIPTOR_RANGE pr[14]{};
            pr[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t5 hdr
            pr[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t6 nr
            pr[2] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t7 depth
            pr[3] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 8, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t8 gtao
            pr[4] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 9, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};  // t9 hist
            pr[5] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 11, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t11 bloom
            pr[6] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 61, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t61 froxel
            pr[7] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 62, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t62 rt_gi
            pr[8] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 50, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t50 sparse_gi
            pr[9] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 38, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t38 fluid_dens
            pr[10] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 58, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t58 rt_refl_ao
            pr[11] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 59, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t59 albedo_metal
            pr[12] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 29, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t29 g_sky_ibl_cubemap
            pr[13] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 12, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t12 g_global_sdf_tex (5% DFAO, #145)
            D3D12_ROOT_PARAMETER pp[23]{};
            pp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pp[0].Descriptor = {0, 0};
            for (int i = 0; i < 6; ++i) {
                pp[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                pp[1 + i].DescriptorTable = {1, &pr[i]};
                pp[1 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            }
            pp[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pp[7].Descriptor = {60, 0}; // t60 ae_state
            pp[7].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            pp[8].DescriptorTable = {1, &pr[6]};
            pp[8].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            pp[9].DescriptorTable = {1, &pr[7]}; // t62
            pp[9].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[10].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pp[10].Descriptor = {28, 0}; // b28 PostExtraCB
            pp[10].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[11].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            pp[11].DescriptorTable = {1, &pr[8]}; // t50
            pp[11].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[12].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pp[12].Descriptor = {21, 0}; // b21 CloudsCB
            pp[12].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[13].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pp[13].Descriptor = {19, 0}; // b19 FluidVolCB
            pp[13].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[14].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            pp[14].DescriptorTable = {1, &pr[9]}; // t38
            pp[14].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[15].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            pp[15].DescriptorTable = {1, &pr[10]}; // t58 rt_refl_ao
            pp[15].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[16].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            pp[16].DescriptorTable = {1, &pr[11]}; // t59 albedo_metal
            pp[16].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[17].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pp[17].Descriptor = {28, 0}; // t28 g_rt_tlas
            pp[17].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[18].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pp[18].Descriptor = {37, 0}; // t37 g_rt_inst_meta
            pp[18].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[19].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            pp[19].DescriptorTable = {1, &pr[12]}; // t29 g_sky_ibl_cubemap
            pp[19].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[20].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pp[20].Descriptor = {65, 0}; // t65 g_rt_inst_geom
            pp[20].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[21].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pp[21].Descriptor = {4, 0}; // b4 SdfGiCB (#145)
            pp[21].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            pp[22].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            pp[22].DescriptorTable = {1, &pr[13]}; // t12 g_global_sdf_tex (#145)
            pp[22].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

            D3D12_STATIC_SAMPLER_DESC psamps[3]{};
            psamps[0].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            psamps[0].AddressU = psamps[0].AddressV = psamps[0].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            psamps[0].MaxAnisotropy = 1;
            psamps[0].ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            psamps[0].MinLOD = 0.0f;
            psamps[0].MaxLOD = D3D12_FLOAT32_MAX;
            psamps[0].ShaderRegister = 0; psamps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            psamps[1].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
            psamps[1].AddressU = psamps[1].AddressV = psamps[1].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            psamps[1].MaxAnisotropy = 1;
            psamps[1].ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            psamps[1].MinLOD = 0.0f;
            psamps[1].MaxLOD = D3D12_FLOAT32_MAX;
            psamps[1].ShaderRegister = 1; psamps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            psamps[2].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            psamps[2].AddressU = psamps[2].AddressV = psamps[2].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            psamps[2].MaxAnisotropy = 1;
            psamps[2].ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            psamps[2].MinLOD = 0.0f;
            psamps[2].MaxLOD = D3D12_FLOAT32_MAX;
            psamps[2].ShaderRegister = 2; psamps[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

            D3D12_ROOT_SIGNATURE_FLAGS prs_flags = visbuf_sm66_supported_
                ? D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED : D3D12_ROOT_SIGNATURE_FLAG_NONE;
            D3D12_ROOT_SIGNATURE_DESC prs{23, pp, 3, psamps, prs_flags};
            if (SerializeRootSig(prs, post_root_sig_)) {
                auto makePostPso = [&](const char* entry, DXGI_FORMAT fmt0, DXGI_FORMAT fmt1, ComPtr<ID3D12PipelineState>& out, int blend_mode = 0, const char* prof = "ps_6_5") {
                    std::vector<uint8_t> psb;
                    if (!CompileShaderCached(hlsl_source_, entry, prof, psb, false) || psb.empty()) {
                        std::fprintf(stderr, "[DX12] post shader compile failed: %s\n", entry);
                        return;
                    }
                    dxil_keep.push_back(std::move(psb));
                    const auto& psRef = dxil_keep.back();
                    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
                    d.pRootSignature = post_root_sig_.Get();
                    d.VS = {skyVS.data(), skyVS.size()};
                    d.PS = {psRef.data(), psRef.size()};
                    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
                    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
                    d.RasterizerState.DepthClipEnable = TRUE;
                    d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                    if (blend_mode == 2) { // alpha blend (energy-conserving bloom upsample / clouds / fluid)
                        auto& rt = d.BlendState.RenderTarget[0];
                        rt.BlendEnable = TRUE;
                        rt.SrcBlend = D3D12_BLEND_SRC_ALPHA; rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA; rt.BlendOp = D3D12_BLEND_OP_ADD;
                        rt.SrcBlendAlpha = D3D12_BLEND_ZERO; rt.DestBlendAlpha = D3D12_BLEND_ONE; rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                    }
                    d.SampleMask = UINT_MAX;
                    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
                    d.NumRenderTargets = (fmt1 == DXGI_FORMAT_UNKNOWN) ? 1u : 2u;
                    d.RTVFormats[0] = fmt0;
                    if (fmt1 != DXGI_FORMAT_UNKNOWN) {
                        d.RTVFormats[1] = fmt1;
                        d.BlendState.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                    }
                    d.DSVFormat = DXGI_FORMAT_UNKNOWN;
                    d.SampleDesc.Count = 1;
                    d.DepthStencilState.DepthEnable = FALSE;
                    queueGfxPso(entry, d, out);
                };
                makePostPso("gtao_ps", DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_UNKNOWN, gtao_pso_);
                makePostPso("gtao_blur_ps", DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_UNKNOWN, gtao_blur_pso_);
                makePostPso("viogi_composite_ps", DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, viogi_pso_, 0, pbr_ps_prof);
                makePostPso("bloom_threshold_ps", DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, bloom_thresh_pso_);
                makePostPso("bloom_down_ps", DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, bloom_down_pso_);
                makePostPso("bloom_up_ps", DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, bloom_up_pso_, 2);
                makePostPso("taa_tonemap_mrt_ps", DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, taa_tonemap_pso_);
            }
        }

        // 10. Live DXR 1.1 Inline RayQuery + ReSTIR + SVGF + Prev-GBuffer History Compute RS & PSOs
        {
            D3D12_STATIC_SAMPLER_DESC csamps[3]{};
            csamps[0] = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_ALL};
            csamps[1] = {D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 1, 0, D3D12_SHADER_VISIBILITY_ALL};
            csamps[2] = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 2, 0, D3D12_SHADER_VISIBILITY_ALL};

            // rt_rs_: b0, b8, t5, t6, t7, t28(TLAS), t37(meta), u10, u12, t29(sky_ibl), t65(geom), b11(SurfaceCacheCB), t32..t35(probe_sh), t1(shadow_arr)
            D3D12_DESCRIPTOR_RANGE rtr[8]{};
            rtr[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            rtr[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            rtr[2] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            rtr[3] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 10, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            rtr[4] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 12, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            rtr[5] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 29, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            rtr[6] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 32, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            rtr[7] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_ROOT_PARAMETER rtp[14]{};
            rtp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; rtp[0].Descriptor = {0, 0};
            rtp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; rtp[1].Descriptor = {8, 0};
            for (int i = 0; i < 3; ++i) { rtp[2 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rtp[2 + i].DescriptorTable = {1, &rtr[i]}; }
            rtp[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rtp[5].Descriptor = {28, 0}; // TLAS
            rtp[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rtp[6].Descriptor = {37, 0}; // meta
            rtp[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rtp[7].DescriptorTable = {1, &rtr[3]}; // u10
            rtp[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rtp[8].DescriptorTable = {1, &rtr[4]}; // u12
            rtp[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rtp[9].DescriptorTable = {1, &rtr[5]}; // t29 sky_ibl
            rtp[10].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rtp[10].Descriptor = {65, 0}; // t65 g_rt_inst_geom
            rtp[11].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; rtp[11].Descriptor = {11, 0}; // b11 SurfaceCacheCB
            rtp[12].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rtp[12].DescriptorTable = {1, &rtr[6]}; // t32..t35 probe_sh
            rtp[13].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rtp[13].DescriptorTable = {1, &rtr[7]}; // t1 shadow_arr
            D3D12_ROOT_SIGNATURE_FLAGS rtrs_flags = visbuf_sm66_supported_
                ? D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED : D3D12_ROOT_SIGNATURE_FLAG_NONE;
            D3D12_ROOT_SIGNATURE_DESC rtrs{14, rtp, 3, csamps, rtrs_flags};
            if (SerializeRootSig(rtrs, rt_rs_)) {
                queueComputePso("rt_multi_bounce_gi_cs", rt_rs_.Get(), rt_multibounce_pso_, rt_cs_prof);
                queueComputePso("rt_refl_ao_cs", rt_rs_.Get(), rt_refl_ao_pso_, rt_cs_prof);
            }

            // rt_svgf_rs_: b0, b8, t6, t7, t24, t25, t26, u13, u14, t74(prev_depth), t75(prev_normal), u51, u52 (#145)
            D3D12_DESCRIPTOR_RANGE svr[11]{};
            svr[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            svr[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            svr[2] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 24, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            svr[3] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 25, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            svr[4] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 26, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            svr[5] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 13, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            svr[6] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 14, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            svr[7] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 74, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            svr[8] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 75, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            svr[9] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 51, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            svr[10] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 52, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_ROOT_PARAMETER svp[13]{};
            svp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; svp[0].Descriptor = {0, 0};
            svp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; svp[1].Descriptor = {8, 0};
            for (int i = 0; i < 11; ++i) { svp[2 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; svp[2 + i].DescriptorTable = {1, &svr[i]}; }
            D3D12_ROOT_SIGNATURE_DESC svrs{13, svp, 3, csamps, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(svrs, rt_svgf_rs_)) {
                queueComputePso("rt_restir_temporal_cs", rt_svgf_rs_.Get(), rt_restir_temporal_pso_);
                queueComputePso("rt_restir_spatial_cs", rt_svgf_rs_.Get(), rt_restir_spatial_pso_);
                queueComputePso("rt_svgf_temporal_cs", rt_svgf_rs_.Get(), rt_svgf_temporal_pso_);
                queueComputePso("rt_svgf_atrous_cs", rt_svgf_rs_.Get(), rt_svgf_atrous_pso_);
                queueComputePso("rt_refl_ao_denoise_cs", rt_svgf_rs_.Get(), rt_refl_ao_denoise_pso_);
                queueComputePso("rt_copy_gbuffer_history_cs", rt_svgf_rs_.Get(), rt_copy_gbuffer_history_pso_);
            }
        }

        // 11. Core Clustered Light Cull (VSM/Froxel/PointShadow/LDR/RT-basic/Meshlet/VisBuf/etc. compile lazily!)
        {
            D3D12_ROOT_PARAMETER cp[5]{};
            cp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; cp[0].Descriptor = {0, 0};
            cp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; cp[1].Descriptor = {5, 0};
            cp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; cp[2].Descriptor = {18, 0};
            cp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; cp[3].Descriptor = {6, 0};
            cp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; cp[4].Descriptor = {7, 0};
            D3D12_ROOT_SIGNATURE_DESC crs{5, cp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(crs, clustered_cull_rs_)) {
                queueComputePso("clustered_light_cull_cs", clustered_cull_rs_.Get(), clustered_cull_pso_);
            }
        }

        // Issue #146: Execute all core driver PSO creations in parallel across CPU cores!
        std::atomic<size_t> next_pso_idx{0u};
        std::atomic<bool> required_failed{false};
        const size_t hw_threads = std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()));
        const size_t worker_cnt = std::min<size_t>(8u, std::min<size_t>(hw_threads, pso_jobs.size()));
        auto runWorker = [&]() {
            for (;;) {
                const size_t i = next_pso_idx.fetch_add(1u, std::memory_order_relaxed);
                if (i >= pso_jobs.size()) break;
                const auto& j = pso_jobs[i];
                HRESULT hr = j.is_compute
                    ? CreateCachedComputePSO(j.name, j.cs_desc, *j.out_pso)
                    : CreateCachedGraphicsPSO(j.name, j.gfx_desc, *j.out_pso);
                if (FAILED(hr)) {
                    std::fprintf(stderr, "[DX12] %s create failed: 0x%08lX\n", j.name, static_cast<unsigned long>(hr));
                    if (j.required) required_failed.store(true, std::memory_order_release);
                }
            }
        };
        if (worker_cnt <= 1u) {
            runWorker();
        } else {
            std::vector<std::thread> workers;
            workers.reserve(worker_cnt);
            for (size_t w = 0; w < worker_cnt; ++w) workers.emplace_back(runWorker);
            for (auto& t : workers) {
                if (t.joinable()) t.join();
            }
        }
        return !required_failed.load(std::memory_order_acquire);
    }

    // Helper for allocating 2D UAV+SRV compute targets (NPSR|PSR initial state, reusable descriptors)
    bool CreateUavSrvTex2D(int tw, int th, DXGI_FORMAT fmt, ComPtr<ID3D12Resource>& out_res, uint32_t& out_srv, uint32_t& out_uav) {
        if (!device_ || !srv_heap_) return false;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = static_cast<UINT64>(std::max(1, tw));
        rd.Height = static_cast<UINT>(std::max(1, th));
        rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = fmt; rd.SampleDesc.Count = 1;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                                    nullptr, IID_PPV_ARGS(&out_res)))) {
            return false;
        }
        if (out_srv == 0u) {
            if (next_srv_index_ >= kSrvHeapCapacity) return false;
            out_srv = next_srv_index_++;
        }
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = fmt; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.Texture2D.MipLevels = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE sh_h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        sh_h.ptr += static_cast<SIZE_T>(out_srv) * srv_step_;
        device_->CreateShaderResourceView(out_res.Get(), &sd, sh_h);
        if (out_uav == 0u) {
            if (next_srv_index_ >= kSrvHeapCapacity) return false;
            out_uav = next_srv_index_++;
        }
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = fmt; ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        D3D12_CPU_DESCRIPTOR_HANDLE uh_h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        uh_h.ptr += static_cast<SIZE_T>(out_uav) * srv_step_;
        device_->CreateUnorderedAccessView(out_res.Get(), nullptr, &ud, uh_h);
        return true;
    }

    // Issue #156: Lazy on-demand target allocators (eliminates ~245 MB of unused eager VRAM allocations at 1080p!)
    void EnsureAuxTargets() {
        if ((velocity_rt_ && actor_pick_rt_) || !device_ || !rtv_heap_ || !srv_heap_ || width_ <= 0 || height_ <= 0) return;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rtv0 = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
        D3D12_RESOURCE_DESC base{};
        base.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        base.Width = static_cast<UINT64>(width_); base.Height = static_cast<UINT>(height_);
        base.DepthOrArraySize = 1; base.MipLevels = 1; base.SampleDesc.Count = 1;
        base.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        if (!velocity_rt_) {
            D3D12_RESOURCE_DESC vdesc = base; vdesc.Format = DXGI_FORMAT_R32G32_FLOAT;
            D3D12_CLEAR_VALUE vcv{}; vcv.Format = vdesc.Format;
            if (SUCCEEDED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &vdesc,
                                                           D3D12_RESOURCE_STATE_COPY_SOURCE, &vcv, IID_PPV_ARGS(&velocity_rt_)))) {
                auto rtv2 = rtv0; rtv2.ptr += static_cast<SIZE_T>(2u) * rtv_step_;
                device_->CreateRenderTargetView(velocity_rt_.Get(), nullptr, rtv2);
                if (velocity_srv_index_ == 0u) velocity_srv_index_ = next_srv_index_++;
                D3D12_SHADER_RESOURCE_VIEW_DESC vsrv{};
                vsrv.Format = DXGI_FORMAT_R32G32_FLOAT; vsrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                vsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; vsrv.Texture2D.MipLevels = 1;
                D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                h.ptr += static_cast<SIZE_T>(velocity_srv_index_) * srv_step_;
                device_->CreateShaderResourceView(velocity_rt_.Get(), &vsrv, h);
            }
        }
        if (!actor_pick_rt_) {
            D3D12_RESOURCE_DESC pdesc = base; pdesc.Format = DXGI_FORMAT_R32_UINT;
            D3D12_CLEAR_VALUE pcv{}; pcv.Format = pdesc.Format;
            if (SUCCEEDED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &pdesc,
                                                           D3D12_RESOURCE_STATE_COPY_SOURCE, &pcv, IID_PPV_ARGS(&actor_pick_rt_)))) {
                auto rtv3 = rtv0; rtv3.ptr += static_cast<SIZE_T>(3u) * rtv_step_;
                device_->CreateRenderTargetView(actor_pick_rt_.Get(), nullptr, rtv3);
            }
        }
    }

    void EnsureSunDirectTarget() {
        if (sun_direct_rt_ || !device_ || !rtv_heap_ || !srv_heap_ || width_ <= 0 || height_ <= 0) return;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = static_cast<UINT64>(width_); rd.Height = static_cast<UINT>(height_);
        rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.Format = DXGI_FORMAT_R11G11B10_FLOAT;
        rd.SampleDesc.Count = 1; rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE cv{}; cv.Format = rd.Format;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                    &cv, IID_PPV_ARGS(&sun_direct_rt_)))) return;
        auto rtv14 = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
        rtv14.ptr += static_cast<SIZE_T>(14u) * rtv_step_;
        device_->CreateRenderTargetView(sun_direct_rt_.Get(), nullptr, rtv14);
        if (sun_direct_srv_index_ == 0u) sun_direct_srv_index_ = next_srv_index_++;
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_R11G11B10_FLOAT; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sd.Texture2D.MipLevels = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        sh.ptr += static_cast<SIZE_T>(sun_direct_srv_index_) * srv_step_;
        device_->CreateShaderResourceView(sun_direct_rt_.Get(), &sd, sh);
    }

    void EnsureVisBufTargets() {
        if ((visbuf_sw_depth_ && visbuf_sw_vis_ && visbuf_tiles_ && visbuf_stats_buf_) || !device_ || width_ <= 0 || height_ <= 0) return;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
        auto up_hp_vb = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        const uint32_t pixels = static_cast<uint32_t>(width_) * static_cast<uint32_t>(height_);
        const uint32_t tiles = ((static_cast<uint32_t>(width_) + 15u) / 16u) * ((static_cast<uint32_t>(height_) + 15u) / 16u);
        auto sw_rd = MakeBufferDesc(sizeof(uint32_t) * pixels, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto tl_rd = MakeBufferDesc(sizeof(uint32_t) * std::max(1u, tiles), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto st_rd = MakeBufferDesc(32u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto ind_rd = MakeBufferDesc(16u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto strb_rd = MakeBufferDesc(48u);
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &sw_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&visbuf_sw_depth_));
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &sw_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&visbuf_sw_vis_));
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &tl_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&visbuf_tiles_));
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &st_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&visbuf_stats_buf_));
        if (!vb_indirect_args_buf_) {
            device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ind_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&vb_indirect_args_buf_));
        }
        if (!vb_zero_stats_buf_) {
            auto zrd = MakeBufferDesc(32u);
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp_vb, D3D12_HEAP_FLAG_NONE, &zrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&vb_zero_stats_buf_)))) {
                void* zp = nullptr;
                if (SUCCEEDED(vb_zero_stats_buf_->Map(0, nullptr, &zp)) && zp) { std::memset(zp, 0, 32u); vb_zero_stats_buf_->Unmap(0, nullptr); }
            }
        }
        if (!vb_init_indirect_buf_) {
            auto ird = MakeBufferDesc(16u);
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp_vb, D3D12_HEAP_FLAG_NONE, &ird, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&vb_init_indirect_buf_)))) {
                void* ip = nullptr;
                if (SUCCEEDED(vb_init_indirect_buf_->Map(0, nullptr, &ip)) && ip) {
                    const uint32_t init_args[4] = {0u, 1u, 1u, 0u};
                    std::memcpy(ip, init_args, sizeof(init_args));
                    vb_init_indirect_buf_->Unmap(0, nullptr);
                }
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (!visbuf_stats_rb_[i]) {
                if (SUCCEEDED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &strb_rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&visbuf_stats_rb_[i])))) {
                    void* mp = nullptr;
                    if (SUCCEEDED(visbuf_stats_rb_[i]->Map(0, nullptr, &mp)) && mp) {
                        visbuf_stats_mapped_[i] = static_cast<uint32_t*>(mp);
                        std::memset(mp, 0, 48u);
                    }
                }
            }
        }
    }

    void EnsureRtTargets(bool need_restir) {
        if (!device_ || !srv_heap_ || width_ <= 0 || height_ <= 0) return;
        const int hw = std::max(1, width_ / 2), hh = std::max(1, height_ / 2);
        const int qw = std::max(1, width_ / 4), qh = std::max(1, height_ / 4);
        const int rt_div = (rt_res_divisor_ >= 4u) ? 4 : 2;
        const int rhw = std::max(1, width_ / rt_div), rhh = std::max(1, height_ / rt_div);
        if (!rt_raw_tex_) {
            CreateUavSrvTex2D(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_raw_tex_,         rt_raw_srv_,         rt_raw_uav_);
            CreateUavSrvTex2D(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_svgf_hist_[0],    rt_svgf_srv_[0],     rt_svgf_uav_[0]);
            CreateUavSrvTex2D(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_svgf_hist_[1],    rt_svgf_srv_[1],     rt_svgf_uav_[1]);
            CreateUavSrvTex2D(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_svgf_moments_[0], rt_svgf_mom_srv_[0], rt_svgf_mom_uav_[0]);
            CreateUavSrvTex2D(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_svgf_moments_[1], rt_svgf_mom_srv_[1], rt_svgf_mom_uav_[1]);
            CreateUavSrvTex2D(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_svgf_ping_tex_,   rt_svgf_ping_srv_,   rt_svgf_ping_uav_);
            CreateUavSrvTex2D(rhw, rhh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_refl_ao_raw_,     rt_refl_ao_raw_srv_, rt_refl_ao_raw_uav_);
            CreateUavSrvTex2D(rhw, rhh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_refl_ao_hist_[0], rt_refl_ao_srv_[0],  rt_refl_ao_uav_[0]);
            CreateUavSrvTex2D(rhw, rhh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_refl_ao_hist_[1], rt_refl_ao_srv_[1],  rt_refl_ao_uav_[1]);
            // Issue #145: Half-res previous-frame G-Buffer depth & normal history for exact temporal disocclusion
            CreateUavSrvTex2D(hw, hh, DXGI_FORMAT_R32_FLOAT,           rt_prev_depth_,     rt_prev_depth_srv_,  rt_prev_depth_uav_);
            CreateUavSrvTex2D(hw, hh, DXGI_FORMAT_R16G16B16A16_FLOAT,  rt_prev_normal_,    rt_prev_normal_srv_, rt_prev_normal_uav_);
            rt_temporal_valid_ = false;
            rt_refl_ao_valid_ = false;
            rt_prev_gbuf_valid_ = false;
        }
        if (need_restir && !rt_restir_hist_[0]) {
            CreateUavSrvTex2D(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_restir_hist_[0],     rt_restir_srv_[0], rt_restir_uav_[0]);
            CreateUavSrvTex2D(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_restir_hist_[1],     rt_restir_srv_[1], rt_restir_uav_[1]);
            CreateUavSrvTex2D(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_restir_spatial_tex_, rt_restir_sp_srv_, rt_restir_sp_uav_);
            rt_restir_valid_ = false;
        }
    }

    void EnsureSparseGiTargets() {
        if ((sparse_gi_uav_tex_ && sparse_gi_ping_tex_) || !device_ || !srv_heap_ || width_ <= 0 || height_ <= 0) return;
        const int hw = std::max(1, width_ / 2), hh = std::max(1, height_ / 2);
        CreateUavSrvTex2D(hw, hh, DXGI_FORMAT_R16G16B16A16_FLOAT, sparse_gi_uav_tex_,  sparse_gi_srv_,      sparse_gi_uav_);
        CreateUavSrvTex2D(hw, hh, DXGI_FORMAT_R16G16B16A16_FLOAT, sparse_gi_ping_tex_, sparse_gi_ping_srv_, sparse_gi_ping_uav_);
    }

    void EnsureFroxelResources() {
        if ((froxel_scatter_tex_ && froxel_accum_tex_) || !device_ || !srv_heap_) return;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC fd{};
        fd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        fd.Width = 128; fd.Height = 72; fd.DepthOrArraySize = 48;
        fd.MipLevels = 1; fd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        fd.SampleDesc.Count = 1;
        fd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &fd,
                                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&froxel_scatter_tex_));
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &fd,
                                         D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&froxel_accum_tex_));
        auto make3dViews = [&](ID3D12Resource* tex, uint32_t& srv_i, uint32_t& uav_i) {
            if (!tex) return;
            if (srv_i == 0u) srv_i = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC s{};
            s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            s.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            s.Texture3D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            sh.ptr += static_cast<SIZE_T>(srv_i) * srv_step_;
            device_->CreateShaderResourceView(tex, &s, sh);
            if (uav_i == 0u) uav_i = next_srv_index_++;
            D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
            u.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            u.Texture3D.WSize = 48;
            D3D12_CPU_DESCRIPTOR_HANDLE uh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            uh.ptr += static_cast<SIZE_T>(uav_i) * srv_step_;
            device_->CreateUnorderedAccessView(tex, nullptr, &u, uh);
        };
        make3dViews(froxel_scatter_tex_.Get(), froxel_scatter_srv_index_, froxel_scatter_uav_index_);
        make3dViews(froxel_accum_tex_.Get(), froxel_accum_srv_index_, froxel_accum_uav_index_);
    }

    void EnsureVsmResources() {
        if (vsm_physical_atlas_ || !device_ || !srv_heap_ || !dsv_heap_) return;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);

        D3D12_RESOURCE_DESC pt_desc{};
        pt_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        pt_desc.Width = 128; pt_desc.Height = 512; pt_desc.DepthOrArraySize = 1; pt_desc.MipLevels = 1;
        pt_desc.Format = DXGI_FORMAT_R32_UINT; pt_desc.SampleDesc.Count = 1;
        if (SUCCEEDED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &pt_desc,
                                                       D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr,
                                                       IID_PPV_ARGS(&vsm_page_table_tex_)))) {
            if (vsm_page_table_srv_index_ == 0u) vsm_page_table_srv_index_ = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Format = DXGI_FORMAT_R32_UINT; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Texture2D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            sh.ptr += static_cast<SIZE_T>(vsm_page_table_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(vsm_page_table_tex_.Get(), &sd, sh);

            UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
            device_->GetCopyableFootprints(&pt_desc, 0, 1, 0, &vsm_pt_fp_, &num_rows, &row_bytes, &total_bytes);
            auto stg_rd = MakeBufferDesc(std::max<UINT64>(total_bytes, 256ull));
            for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
                device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &stg_rd,
                                                 D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&vsm_pt_staging_[s]));
            }
        }

        // 4096x4096 R32_TYPELESS VSM Physical Depth Atlas (67.1 MB — allocated ONLY when VSM is enabled!)
        D3D12_RESOURCE_DESC at_desc{};
        at_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        at_desc.Width = 4096; at_desc.Height = 4096; at_desc.DepthOrArraySize = 1; at_desc.MipLevels = 1;
        at_desc.Format = DXGI_FORMAT_R32_TYPELESS; at_desc.SampleDesc.Count = 1;
        at_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE acv{}; acv.Format = DXGI_FORMAT_D32_FLOAT; acv.DepthStencil.Depth = 1.0f;
        if (SUCCEEDED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &at_desc,
                                                       D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &acv,
                                                       IID_PPV_ARGS(&vsm_physical_atlas_)))) {
            D3D12_DEPTH_STENCIL_VIEW_DESC dsvd{};
            dsvd.Format = DXGI_FORMAT_D32_FLOAT; dsvd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
            D3D12_CPU_DESCRIPTOR_HANDLE dh = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
            dh.ptr += static_cast<SIZE_T>(28u) * dsv_step_;
            device_->CreateDepthStencilView(vsm_physical_atlas_.Get(), &dsvd, dh);
            if (vsm_atlas_srv_index_ == 0u) vsm_atlas_srv_index_ = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Format = DXGI_FORMAT_R32_FLOAT; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Texture2D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            sh.ptr += static_cast<SIZE_T>(vsm_atlas_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(vsm_physical_atlas_.Get(), &sd, sh);
        }

        const UINT64 req_bytes = 65536u * sizeof(uint32_t);
        auto req_uav_rd = MakeBufferDesc(req_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto req_buf_rd = MakeBufferDesc(req_bytes);
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &req_uav_rd,
                                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&vsm_page_req_buf_));
        if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &req_buf_rd,
                                                       D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&vsm_zero_req_buf_)))) {
            void* zp = nullptr;
            if (SUCCEEDED(vsm_zero_req_buf_->Map(0, nullptr, &zp)) && zp) {
                std::memset(zp, 0, static_cast<size_t>(req_bytes));
                vsm_zero_req_buf_->Unmap(0, nullptr);
            }
        }
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &req_buf_rd,
                                             D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&vsm_page_req_rb_[s]));
            vsm_req_rb_valid_[s] = false;
            vsm_req_rb_fence_[s] = 0u;
        }
        vsm_last_written_slot_ = UINT_MAX;
    }

    bool EnsureProbeShTextures(int nx, int ny, int nz) {
        if (!device_ || !srv_heap_ || nx <= 0 || ny <= 0 || nz <= 0) return false;
        if (probe_sh_tex_[0] && probe_sh_tex_dims_[0] == nx && probe_sh_tex_dims_[1] == ny && probe_sh_tex_dims_[2] == nz) {
            return true;
        }
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC t3d{};
        t3d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        t3d.Width = static_cast<UINT64>(nx);
        t3d.Height = static_cast<UINT>(ny);
        t3d.DepthOrArraySize = static_cast<UINT16>(nz);
        t3d.MipLevels = 1;
        t3d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        t3d.SampleDesc.Count = 1;
        t3d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        constexpr D3D12_RESOURCE_STATES kProbeSrvState =
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        for (int k = 0; k < 4; ++k) {
            ComPtr<ID3D12Resource> nt;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &t3d,
                                                        kProbeSrvState, nullptr, IID_PPV_ARGS(&nt)))) {
                return false;
            }
            probe_sh_tex_[k] = std::move(nt);
            D3D12_SHADER_RESOURCE_VIEW_DESC tsrv{};
            tsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            tsrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            tsrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            tsrv.Texture3D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE tsh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            tsh.ptr += static_cast<SIZE_T>(probe_sh_srv_base_ + static_cast<uint32_t>(k)) * srv_step_;
            device_->CreateShaderResourceView(probe_sh_tex_[k].Get(), &tsrv, tsh);

            D3D12_UNORDERED_ACCESS_VIEW_DESC tuav{};
            tuav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            tuav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            tuav.Texture3D.WSize = static_cast<UINT>(nz);
            D3D12_CPU_DESCRIPTOR_HANDLE tuh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            tuh.ptr += static_cast<SIZE_T>(probe_sh_uav_base_ + static_cast<uint32_t>(k)) * srv_step_;
            device_->CreateUnorderedAccessView(probe_sh_tex_[k].Get(), nullptr, &tuav, tuh);
        }
        probe_sh_tex_dims_[0] = nx;
        probe_sh_tex_dims_[1] = ny;
        probe_sh_tex_dims_[2] = nz;
        return true;
    }

    bool CreateRenderTargets(int w, int h) {
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);

        // Issue #156: Reset ALL lazy optional targets on init/resize so they only consume VRAM when actually used!
        velocity_rt_.Reset(); actor_pick_rt_.Reset(); sun_direct_rt_.Reset();
        scene_color_copy_.Reset(); scene_depth_copy_.Reset();
        rt_raw_tex_.Reset(); rt_restir_hist_[0].Reset(); rt_restir_hist_[1].Reset(); rt_restir_spatial_tex_.Reset();
        rt_svgf_hist_[0].Reset(); rt_svgf_hist_[1].Reset(); rt_svgf_moments_[0].Reset(); rt_svgf_moments_[1].Reset();
        rt_svgf_ping_tex_.Reset(); rt_refl_ao_raw_.Reset(); rt_refl_ao_hist_[0].Reset(); rt_refl_ao_hist_[1].Reset();
        rt_prev_depth_.Reset(); rt_prev_normal_.Reset();
        sparse_gi_uav_tex_.Reset(); sparse_gi_ping_tex_.Reset();
        contact_sheet_tex_.Reset(); contact_sheet_rb_.Reset();
        visbuf_sw_depth_.Reset(); visbuf_sw_vis_.Reset(); visbuf_tiles_.Reset(); visbuf_stats_buf_.Reset();
        readback_buf_.Reset(); velocity_rb_.Reset(); pick_rb_.Reset();
        rt_sun_raw_.Reset(); rt_sun_denoise_[0].Reset(); rt_sun_denoise_[1].Reset();
        rt_restir_di_res_[0].Reset(); rt_restir_di_res_[1].Reset();
        rt_restir_di_raw_.Reset(); rt_restir_di_denoise_[0].Reset(); rt_restir_di_denoise_[1].Reset();
        hdr_resolve_tmp_.Reset();
        rt_temporal_valid_ = false;
        rt_restir_valid_ = false;
        rt_refl_ao_valid_ = false;
        rt_prev_gbuf_valid_ = false;
        rt_sun_hist_valid_ = false;
        rt_restir_di_hist_valid_ = false;

        // RTV 0: Display Color (B8G8R8A8_UNORM)
        D3D12_RESOURCE_DESC cdesc{};
        cdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        cdesc.Width = static_cast<UINT64>(w); cdesc.Height = static_cast<UINT>(h);
        cdesc.DepthOrArraySize = 1; cdesc.MipLevels = 1;
        cdesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        cdesc.SampleDesc.Count = 1; cdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE ccv{}; ccv.Format = cdesc.Format; ccv.Color[0] = 0.35f; ccv.Color[1] = 0.55f; ccv.Color[2] = 0.80f; ccv.Color[3] = 1.0f;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &cdesc,
                                                    D3D12_RESOURCE_STATE_COPY_SOURCE, &ccv, IID_PPV_ARGS(&offscreen_color_)))) return false;
        auto rtv0 = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
        device_->CreateRenderTargetView(offscreen_color_.Get(), nullptr, rtv0);
        if (offscreen_color_srv_index_ == 0u) offscreen_color_srv_index_ = next_srv_index_++;
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC osrv{};
            osrv.Format = DXGI_FORMAT_B8G8R8A8_UNORM; osrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            osrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; osrv.Texture2D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE osh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            osh.ptr += static_cast<SIZE_T>(offscreen_color_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(offscreen_color_.Get(), &osrv, osh);
        }

        // RTV 1: Normal + Roughness (R16G16B16A16_FLOAT)
        D3D12_RESOURCE_DESC nrdesc = cdesc; nrdesc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        D3D12_CLEAR_VALUE zcv{}; zcv.Format = nrdesc.Format;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &nrdesc,
                                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                                    &zcv, IID_PPV_ARGS(&normal_rough_)))) return false;
        auto rtv1 = rtv0; rtv1.ptr += rtv_step_;
        device_->CreateRenderTargetView(normal_rough_.Get(), nullptr, rtv1);
        if (normal_rough_srv_index_ == 0u) normal_rough_srv_index_ = next_srv_index_++;
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC nrsrv{};
            nrsrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            nrsrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            nrsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            nrsrv.Texture2D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE nrh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            nrh.ptr += static_cast<SIZE_T>(normal_rough_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(normal_rough_.Get(), &nrsrv, nrh);
        }

        // HDR color target (RTV 4 + SRV + UAV for VisBuf Shade & in-place RT direct resolve!)
        D3D12_RESOURCE_DESC hdesc = cdesc; hdesc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        hdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE hcv{}; hcv.Format = hdesc.Format;
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &hdesc,
                                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                         &hcv, IID_PPV_ARGS(&hdr_color_));
        auto rtv4 = rtv0; rtv4.ptr += static_cast<SIZE_T>(4u) * rtv_step_;
        device_->CreateRenderTargetView(hdr_color_.Get(), nullptr, rtv4);
        if (hdr_uav_index_ == 0u) hdr_uav_index_ = next_srv_index_++;
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavd{};
        uavd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; uavd.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        D3D12_CPU_DESCRIPTOR_HANDLE uh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        uh.ptr += static_cast<SIZE_T>(hdr_uav_index_) * srv_step_;
        device_->CreateUnorderedAccessView(hdr_color_.Get(), nullptr, &uavd, uh);
        if (hdr_srv_index_ == 0u) hdr_srv_index_ = next_srv_index_++;
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC hsrv{};
            hsrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            hsrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            hsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            hsrv.Texture2D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            sh.ptr += static_cast<SIZE_T>(hdr_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(hdr_color_.Get(), &hsrv, sh);
        }

        // Helper for core HDR post-process render targets
        auto makePostRt = [&](int rw, int rh, DXGI_FORMAT fmt, UINT rtv_slot, ComPtr<ID3D12Resource>& out_res, uint32_t& out_srv,
                              D3D12_RESOURCE_STATES init_state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) {
            D3D12_RESOURCE_DESC rd = cdesc;
            rd.Width = static_cast<UINT64>(std::max(1, rw));
            rd.Height = static_cast<UINT>(std::max(1, rh));
            rd.Format = fmt;
            rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
            D3D12_CLEAR_VALUE cv{}; cv.Format = fmt;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                        init_state, &cv, IID_PPV_ARGS(&out_res)))) {
                return false;
            }
            auto rtv = rtv0; rtv.ptr += static_cast<SIZE_T>(rtv_slot) * rtv_step_;
            device_->CreateRenderTargetView(out_res.Get(), nullptr, rtv);
            if (out_srv == 0u) out_srv = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = fmt; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Texture2D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            sh.ptr += static_cast<SIZE_T>(out_srv) * srv_step_;
            device_->CreateShaderResourceView(out_res.Get(), &sd, sh);
            return true;
        };
        const int hw = std::max(1, w / 2), hh = std::max(1, h / 2);
        const int qw = std::max(1, w / 4), qh = std::max(1, h / 4);
        const int ew = std::max(1, w / 8), eh = std::max(1, h / 8);
        const int sw = std::max(1, w / 16), sh = std::max(1, h / 16);
        makePostRt(w,  h,  DXGI_FORMAT_R16G16B16A16_FLOAT, 5u,  hdr_post_,    hdr_post_srv_index_,
                   D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        makePostRt(hw, hh, DXGI_FORMAT_R16_FLOAT,          6u,  gtao_raw_,    gtao_raw_srv_index_);
        makePostRt(hw, hh, DXGI_FORMAT_R16_FLOAT,          7u,  gtao_blur_,   gtao_blur_srv_index_);
        makePostRt(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, 8u,  bloom_m0_,    bloom_m0_srv_index_);
        makePostRt(ew, eh, DXGI_FORMAT_R16G16B16A16_FLOAT, 9u,  bloom_m1_,    bloom_m1_srv_index_);
        makePostRt(w,  h,  DXGI_FORMAT_R16G16B16A16_FLOAT, 10u, taa_hist_[0], taa_hist_srv_index_[0]);
        makePostRt(w,  h,  DXGI_FORMAT_R16G16B16A16_FLOAT, 11u, taa_hist_[1], taa_hist_srv_index_[1]);
        makePostRt(sw, sh, DXGI_FORMAT_R16G16B16A16_FLOAT, 12u, bloom_m2_,    bloom_m2_srv_index_);
        // RTV 14: Valid NULL RTV descriptor until EnsureSunDirectTarget() allocates sun_direct_rt_ (Issue #156)
        {
            auto rtv14 = rtv0; rtv14.ptr += static_cast<SIZE_T>(14u) * rtv_step_;
            D3D12_RENDER_TARGET_VIEW_DESC null_rtv{};
            null_rtv.Format = DXGI_FORMAT_R11G11B10_FLOAT;
            null_rtv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
            device_->CreateRenderTargetView(nullptr, &null_rtv, rtv14);
        }

        // RTV 13: Linear sqrt(albedo) + metallic G-Buffer MRT (R8G8B8A8_UNORM) for physical GI & Fresnel specular
        {
            D3D12_RESOURCE_DESC amdesc = cdesc;
            amdesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            D3D12_CLEAR_VALUE amcv{}; amcv.Format = amdesc.Format;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &amdesc,
                                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                                        &amcv, IID_PPV_ARGS(&albedo_metal_rt_)))) return false;
            auto rtv13 = rtv0; rtv13.ptr += static_cast<SIZE_T>(13u) * rtv_step_;
            device_->CreateRenderTargetView(albedo_metal_rt_.Get(), nullptr, rtv13);
            if (albedo_metal_srv_index_ == 0u) albedo_metal_srv_index_ = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC amsrv{};
            amsrv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            amsrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            amsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            amsrv.Texture2D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE amh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            amh.ptr += static_cast<SIZE_T>(albedo_metal_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(albedo_metal_rt_.Get(), &amsrv, amh);
        }

        // 5-mip Hi-Z depth pyramid (R32_FLOAT, UAV + SRV per mip)
        {
            D3D12_RESOURCE_DESC hz{};
            hz.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            hz.Width = static_cast<UINT64>(w); hz.Height = static_cast<UINT>(h);
            hz.DepthOrArraySize = 1; hz.MipLevels = 5;
            hz.Format = DXGI_FORMAT_R32_FLOAT; hz.SampleDesc.Count = 1;
            hz.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (SUCCEEDED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &hz,
                                                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&hiz_tex_)))) {
                for (UINT m = 0; m < 5u; ++m) {
                    if (hiz_mip_srv_[m] == 0u) hiz_mip_srv_[m] = next_srv_index_++;
                    D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
                    sd.Format = DXGI_FORMAT_R32_FLOAT; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                    sd.Texture2D.MostDetailedMip = m; sd.Texture2D.MipLevels = 1;
                    D3D12_CPU_DESCRIPTOR_HANDLE hz_sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                    hz_sh.ptr += static_cast<SIZE_T>(hiz_mip_srv_[m]) * srv_step_;
                    device_->CreateShaderResourceView(hiz_tex_.Get(), &sd, hz_sh);

                    if (hiz_mip_uav_[m] == 0u) hiz_mip_uav_[m] = next_srv_index_++;
                    D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
                    ud.Format = DXGI_FORMAT_R32_FLOAT; ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                    ud.Texture2D.MipSlice = m;
                    D3D12_CPU_DESCRIPTOR_HANDLE hdu = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                    hdu.ptr += static_cast<SIZE_T>(hiz_mip_uav_[m]) * srv_step_;
                    device_->CreateUnorderedAccessView(hiz_tex_.Get(), nullptr, &ud, hdu);
                }
            }
        }

        // Depth buffer (R32_TYPELESS so deferred decals & post passes can sample it as R32_FLOAT SRV)
        D3D12_RESOURCE_DESC ddesc = cdesc;
        ddesc.Format = DXGI_FORMAT_R32_TYPELESS;
        ddesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE dcv{}; dcv.Format = DXGI_FORMAT_D32_FLOAT; dcv.DepthStencil.Depth = 1.0f;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ddesc,
                                                    D3D12_RESOURCE_STATE_DEPTH_WRITE, &dcv, IID_PPV_ARGS(&offscreen_depth_)))) return false;
        D3D12_DEPTH_STENCIL_VIEW_DESC dsvd{};
        dsvd.Format = DXGI_FORMAT_D32_FLOAT;
        dsvd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        device_->CreateDepthStencilView(offscreen_depth_.Get(), &dsvd, dsv_heap_->GetCPUDescriptorHandleForHeapStart());
        if (offscreen_depth_srv_index_ == 0u) offscreen_depth_srv_index_ = next_srv_index_++;
        D3D12_SHADER_RESOURCE_VIEW_DESC dsrvd{};
        dsrvd.Format = DXGI_FORMAT_R32_FLOAT;
        dsrvd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        dsrvd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        dsrvd.Texture2D.MipLevels = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE dsrv_h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        dsrv_h.ptr += static_cast<SIZE_T>(offscreen_depth_srv_index_) * srv_step_;
        device_->CreateShaderResourceView(offscreen_depth_.Get(), &dsrvd, dsrv_h);
        return true;
    }

    bool UploadTexture2D(DXGI_FORMAT fmt, int w, int h, int bpp, const uint8_t* pixels,
                         ComPtr<ID3D12Resource>& out_tex, uint32_t& out_srv_idx, bool batch_upload = false) {
        if (next_srv_index_ >= kSrvHeapCapacity) return false;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC tdesc{};
        tdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        tdesc.Width = static_cast<UINT64>(w); tdesc.Height = static_cast<UINT>(h);
        tdesc.DepthOrArraySize = 1; tdesc.MipLevels = 1;
        tdesc.Format = fmt; tdesc.SampleDesc.Count = 1;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &tdesc,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&out_tex)))) return false;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
        device_->GetCopyableFootprints(&tdesc, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto up_rd = MakeBufferDesc(total_bytes);
        ComPtr<ID3D12Resource> staging;
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &up_rd,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&staging)))) return false;
        uint8_t* mapped = nullptr;
        staging->Map(0, nullptr, reinterpret_cast<void**>(&mapped));
        for (int y = 0; y < h; ++y) {
            std::memcpy(mapped + static_cast<size_t>(y) * fp.Footprint.RowPitch,
                        pixels + static_cast<size_t>(y) * static_cast<size_t>(w * bpp),
                        static_cast<size_t>(w * bpp));
        }
        staging->Unmap(0, nullptr);
        if (batch_upload) {
            std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps(1u, fp);
            pending_tex_uploads_.push_back(PendingTexUploadDX12{out_tex, std::move(staging), std::move(fps)});
            pending_tex_staging_bytes_ += total_bytes;
        } else {
            cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
            D3D12_TEXTURE_COPY_LOCATION src{staging.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            src.PlacedFootprint = fp;
            D3D12_TEXTURE_COPY_LOCATION dst{out_tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            auto toSRV = MakeTransition(out_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            cmd_list_->ResourceBarrier(1, &toSRV);
            cmd_list_->Close();
            ID3D12CommandList* lists[] = {cmd_list_.Get()};
            queue_->ExecuteCommandLists(1, lists);
            WaitForGpu();
        }

        if (out_srv_idx == 0u) out_srv_idx = next_srv_index_++;
        D3D12_SHADER_RESOURCE_VIEW_DESC srvd{};
        srvd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvd.Format = fmt; srvd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; srvd.Texture2D.MipLevels = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE cpu_h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        cpu_h.ptr += static_cast<SIZE_T>(out_srv_idx) * srv_step_;
        device_->CreateShaderResourceView(out_tex.Get(), &srvd, cpu_h);
        return true;
    }

    bool CreateDefaultTextures() {
        // Issue #146: Batch all small startup texture uploads into a single GPU submit!
        uint8_t white[4] = {255, 255, 255, 255};
        if (!UploadTexture2D(DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 4, white, white_tex_, white_srv_index_, true)) return false;
        uint8_t zero4[4] = {0, 0, 0, 0};
        if (!UploadTexture2D(DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 4, zero4, zero_rgba8_tex_, zero_rgba8_srv_index_, true)) return false;
        uint16_t zero_hdr[4] = {0, 0, 0, 0};
        if (!UploadTexture2D(DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 1, 8, reinterpret_cast<const uint8_t*>(zero_hdr), zero_hdr_tex_, zero_hdr_srv_index_, true)) return false;
        uint8_t flat_n[4] = {128, 128, 255, 255};
        if (!UploadTexture2D(DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 4, flat_n, flat_normal_tex_, flat_normal_srv_index_, true)) return false;
        {
            auto def_hp3 = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
            D3D12_RESOURCE_DESC d3{};
            d3.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
            d3.Width = 1; d3.Height = 1; d3.DepthOrArraySize = 1; d3.MipLevels = 1;
            d3.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; d3.SampleDesc.Count = 1;
            if (SUCCEEDED(device_->CreateCommittedResource(&def_hp3, D3D12_HEAP_FLAG_NONE, &d3,
                                                           D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                           nullptr, IID_PPV_ARGS(&default_3d_tex_)))) {
                default_3d_srv_index_ = next_srv_index_++;
                D3D12_SHADER_RESOURCE_VIEW_DESC s3{};
                s3.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                s3.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; s3.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D; s3.Texture3D.MipLevels = 1;
                D3D12_CPU_DESCRIPTOR_HANDLE h3 = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                h3.ptr += static_cast<SIZE_T>(default_3d_srv_index_) * srv_step_;
                device_->CreateShaderResourceView(default_3d_tex_.Get(), &s3, h3);
            }
        }

        // 64x64x6x5 RGBA16F GPU Prefiltered Sky IBL Cubemap + 64x64x6x1 mip0 bake source (zero aliasing!)
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        {
            D3D12_RESOURCE_DESC cube_d{};
            cube_d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            cube_d.Width = 64; cube_d.Height = 64; cube_d.DepthOrArraySize = 6;
            cube_d.MipLevels = 5; cube_d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            cube_d.SampleDesc.Count = 1;
            cube_d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &cube_d,
                                                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                        nullptr, IID_PPV_ARGS(&sky_ibl_cube_tex_)))) return false;
            ibl_srv_index_ = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC csrv{};
            csrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            csrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            csrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            csrv.TextureCube.MipLevels = 5;
            D3D12_CPU_DESCRIPTOR_HANDLE ch = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            ch.ptr += static_cast<SIZE_T>(ibl_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(sky_ibl_cube_tex_.Get(), &csrv, ch);

            for (UINT m = 0; m < 5u; ++m) {
                ibl_mip_uav_indices_[m] = next_srv_index_++;
                D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
                ud.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                ud.Texture2DArray.MipSlice = m;
                ud.Texture2DArray.FirstArraySlice = 0;
                ud.Texture2DArray.ArraySize = 6;
                D3D12_CPU_DESCRIPTOR_HANDLE uh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                uh.ptr += static_cast<SIZE_T>(ibl_mip_uav_indices_[m]) * srv_step_;
                device_->CreateUnorderedAccessView(sky_ibl_cube_tex_.Get(), nullptr, &ud, uh);
            }

            D3D12_RESOURCE_DESC src_d = cube_d;
            src_d.MipLevels = 1;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &src_d,
                                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&sky_ibl_src_cube_)))) return false;
            ibl_src_srv_index_ = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC ssrv = csrv;
            ssrv.TextureCube.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE sch = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            sch.ptr += static_cast<SIZE_T>(ibl_src_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(sky_ibl_src_cube_.Get(), &ssrv, sch);

            ibl_src_uav_index_ = next_srv_index_++;
            D3D12_UNORDERED_ACCESS_VIEW_DESC sud{};
            sud.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            sud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            sud.Texture2DArray.MipSlice = 0;
            sud.Texture2DArray.FirstArraySlice = 0;
            sud.Texture2DArray.ArraySize = 6;
            D3D12_CPU_DESCRIPTOR_HANDLE suh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            suh.ptr += static_cast<SIZE_T>(ibl_src_uav_index_) * srv_step_;
            device_->CreateUnorderedAccessView(sky_ibl_src_cube_.Get(), nullptr, &sud, suh);
        }

        // GGX BRDF LUT (64x64 R16G16_FLOAT baked once on GPU by generate_brdf_lut_cs)
        {
            D3D12_RESOURCE_DESC bd{};
            bd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            bd.Width = 64; bd.Height = 64; bd.DepthOrArraySize = 1;
            bd.MipLevels = 1; bd.Format = DXGI_FORMAT_R16G16_FLOAT;
            bd.SampleDesc.Count = 1;
            bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &bd,
                                                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&brdf_lut_tex_)))) {
                return false;
            }
            brdf_srv_index_ = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC bsrv{};
            bsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            bsrv.Format = DXGI_FORMAT_R16G16_FLOAT;
            bsrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            bsrv.Texture2D.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE bsh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            bsh.ptr += static_cast<SIZE_T>(brdf_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(brdf_lut_tex_.Get(), &bsrv, bsh);

            brdf_uav_index_ = next_srv_index_++;
            D3D12_UNORDERED_ACCESS_VIEW_DESC buav{};
            buav.Format = DXGI_FORMAT_R16G16_FLOAT;
            buav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            D3D12_CPU_DESCRIPTOR_HANDLE buh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            buh.ptr += static_cast<SIZE_T>(brdf_uav_index_) * srv_step_;
            device_->CreateUnorderedAccessView(brdf_lut_tex_.Get(), nullptr, &buav, buh);
        }

        // Phase 2: Precomputed Hillaire 2020 Sky Atmosphere LUTs (256x64 Transmittance, 32x32 MultiScatter, 32x32x32 Aerial)
        {
            constexpr D3D12_RESOURCE_STATES kAtmoSrvState =
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            D3D12_RESOURCE_DESC td{};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            td.Width = 256; td.Height = 64; td.DepthOrArraySize = 1;
            td.MipLevels = 1; td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            td.SampleDesc.Count = 1;
            td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &td, kAtmoSrvState, nullptr, IID_PPV_ARGS(&sky_trans_lut_tex_));

            D3D12_RESOURCE_DESC md = td;
            md.Width = 32; md.Height = 32;
            device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &md, kAtmoSrvState, nullptr, IID_PPV_ARGS(&sky_ms_lut_tex_));

            D3D12_RESOURCE_DESC ad{};
            ad.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
            ad.Width = 32; ad.Height = 32; ad.DepthOrArraySize = 32;
            ad.MipLevels = 1; ad.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            ad.SampleDesc.Count = 1;
            ad.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ad, kAtmoSrvState, nullptr, IID_PPV_ARGS(&sky_aerial_lut_tex_));

            // 3 contiguous SRVs (t71..t73) and 3 contiguous UAVs (u44..u46)
            sky_atmo_srv_base_ = next_srv_index_; next_srv_index_ += 3u;
            sky_atmo_uav_base_ = next_srv_index_; next_srv_index_ += 3u;
            auto writeSrv2D = [&](ID3D12Resource* res, uint32_t slot) {
                D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
                sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                sd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                sd.Texture2D.MipLevels = 1;
                D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                h.ptr += static_cast<SIZE_T>(slot) * srv_step_;
                device_->CreateShaderResourceView(res, &sd, h);
            };
            auto writeSrv3D = [&](ID3D12Resource* res, uint32_t slot) {
                D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
                sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                sd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                sd.Texture3D.MipLevels = 1;
                D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                h.ptr += static_cast<SIZE_T>(slot) * srv_step_;
                device_->CreateShaderResourceView(res, &sd, h);
            };
            auto writeUav2D = [&](ID3D12Resource* res, uint32_t slot) {
                D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
                ud.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                h.ptr += static_cast<SIZE_T>(slot) * srv_step_;
                device_->CreateUnorderedAccessView(res, nullptr, &ud, h);
            };
            auto writeUav3D = [&](ID3D12Resource* res, uint32_t slot, UINT depth) {
                D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
                ud.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                ud.Texture3D.WSize = depth;
                D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                h.ptr += static_cast<SIZE_T>(slot) * srv_step_;
                device_->CreateUnorderedAccessView(res, nullptr, &ud, h);
            };
            if (sky_trans_lut_tex_)  { writeSrv2D(sky_trans_lut_tex_.Get(), sky_atmo_srv_base_ + 0u); writeUav2D(sky_trans_lut_tex_.Get(), sky_atmo_uav_base_ + 0u); }
            if (sky_ms_lut_tex_)     { writeSrv2D(sky_ms_lut_tex_.Get(), sky_atmo_srv_base_ + 1u);    writeUav2D(sky_ms_lut_tex_.Get(), sky_atmo_uav_base_ + 1u); }
            if (sky_aerial_lut_tex_) { writeSrv3D(sky_aerial_lut_tex_.Get(), sky_atmo_srv_base_ + 2u); writeUav3D(sky_aerial_lut_tex_.Get(), sky_atmo_uav_base_ + 2u, 32u); }
            sky_atmo_static_luts_baked_ = false;
            sky_aerial_lut_valid_ = false;
        }

        // Issue #156: 3D Froxel Volumetric Fog textures (7.1 MB) are allocated lazily in EnsureFroxelResources()!

        // GPU Auto-Exposure buffers (64-bin uint histogram + float4 state initialized to 1.0 exposure)
        ComPtr<ID3D12Resource> ae_init_stg;
        {
            auto h_rd = MakeBufferDesc(64u * sizeof(uint32_t), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            auto s_rd = MakeBufferDesc(sizeof(float) * 4u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &h_rd,
                                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&ae_hist_buf_));
            device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &s_rd,
                                             D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&ae_state_buf_));
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto stg_rd = MakeBufferDesc(256u);
            if (ae_state_buf_ && SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &stg_rd,
                                                                            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&ae_init_stg)))) {
                float init_ae[4] = {1.0f, 0.26f, 1.0f, 0.0f};
                void* mp = nullptr;
                if (SUCCEEDED(ae_init_stg->Map(0, nullptr, &mp)) && mp) {
                    std::memset(mp, 0, 256u);
                    std::memcpy(mp, init_ae, sizeof(init_ae));
                    ae_init_stg->Unmap(0, nullptr);
                }
            }
        }

        // 3-Cascade 2048x2048x3 Shadow Map Texture2DArray (kept in PSR|NPSR so compute Froxel + RT SoftSun read without barriers)
        D3D12_RESOURCE_DESC sdesc{};
        sdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        sdesc.Width = 2048; sdesc.Height = 2048; sdesc.DepthOrArraySize = 3;
        sdesc.MipLevels = 1; sdesc.Format = DXGI_FORMAT_R32_TYPELESS;
        sdesc.SampleDesc.Count = 1; sdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE scv{}; scv.Format = DXGI_FORMAT_D32_FLOAT; scv.DepthStencil.Depth = 1.0f;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &sdesc,
                                                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &scv,
                                                    IID_PPV_ARGS(&shadow_arr_tex_)))) return false;
        for (UINT ci = 0; ci < 3; ++ci) {
            D3D12_DEPTH_STENCIL_VIEW_DESC dsvd{};
            dsvd.Format = DXGI_FORMAT_D32_FLOAT; dsvd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
            dsvd.Texture2DArray.FirstArraySlice = ci; dsvd.Texture2DArray.ArraySize = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE dh = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
            dh.ptr += static_cast<SIZE_T>(1u + ci) * dsv_step_;
            device_->CreateDepthStencilView(shadow_arr_tex_.Get(), &dsvd, dh);
        }
        shadow_srv_index_ = next_srv_index_++;
        D3D12_SHADER_RESOURCE_VIEW_DESC ssrv{};
        ssrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        ssrv.Format = DXGI_FORMAT_R32_FLOAT; ssrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        ssrv.Texture2DArray.MipLevels = 1; ssrv.Texture2DArray.ArraySize = 3;
        D3D12_CPU_DESCRIPTOR_HANDLE sh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        sh.ptr += static_cast<SIZE_T>(shadow_srv_index_) * srv_step_;
        device_->CreateShaderResourceView(shadow_arr_tex_.Get(), &ssrv, sh);

        // 1x1 R32_FLOAT fallback depth texture (t7, batched into startup upload!)
        {
            float one_d = 1.0f;
            if (!UploadTexture2D(DXGI_FORMAT_R32_FLOAT, 1, 1, 4,
                                 reinterpret_cast<const uint8_t*>(&one_d),
                                 default_depth_tex_, default_depth_srv_index_, true)) {
                return false;
            }
        }
        // 1x1 R32_UINT fallback texture for Texture2D<uint> g_vsm_page_table when VSM is lazily unallocated (D3D12 Debug Layer format match!)
        {
            uint32_t zero_u32 = 0u;
            if (!UploadTexture2D(DXGI_FORMAT_R32_UINT, 1, 1, 4,
                                 reinterpret_cast<const uint8_t*>(&zero_u32),
                                 default_r32u_tex_, default_r32u_srv_index_, true)) {
                return false;
            }
        }

        // Issue #156/#146: Start with a tiny 1x1x24 R32_TYPELESS dummy point-shadow TextureCubeArray (<4 KB)
        // and lazily allocate the full 512x512x24 (25.2 MB) cubemap array in EnsurePointShadowResources() only when pt_shadow_cnt > 0!
        {
            point_shadow_allocated_512_ = false;
            D3D12_RESOURCE_DESC psdesc{};
            psdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            psdesc.Width = 1; psdesc.Height = 1; psdesc.DepthOrArraySize = 24;
            psdesc.MipLevels = 1; psdesc.Format = DXGI_FORMAT_R32_TYPELESS;
            psdesc.SampleDesc.Count = 1;
            psdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            D3D12_CLEAR_VALUE pcv{}; pcv.Format = DXGI_FORMAT_D32_FLOAT; pcv.DepthStencil.Depth = 1.0f;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &psdesc,
                                                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &pcv,
                                                        IID_PPV_ARGS(&point_shadow_cube_tex_)))) {
                return false;
            }
            // Clear all 24 1x1 dummy slices in ONE ClearDepthStencilView call via a 24-slice array DSV!
            D3D12_DEPTH_STENCIL_VIEW_DESC dsvd{};
            dsvd.Format = DXGI_FORMAT_D32_FLOAT;
            dsvd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
            dsvd.Texture2DArray.FirstArraySlice = 0;
            dsvd.Texture2DArray.ArraySize = 24;
            D3D12_CPU_DESCRIPTOR_HANDLE dh0 = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
            dh0.ptr += static_cast<SIZE_T>(4u) * dsv_step_;
            device_->CreateDepthStencilView(point_shadow_cube_tex_.Get(), &dsvd, dh0);

            cmd_alloc_->Reset();
            cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
            if (ae_state_buf_ && ae_init_stg) {
                cmd_list_->CopyBufferRegion(ae_state_buf_.Get(), 0, ae_init_stg.Get(), 0, sizeof(float) * 4u);
                auto aeToSr = MakeTransition(ae_state_buf_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &aeToSr);
            }
            auto toDw = MakeTransition(point_shadow_cube_tex_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            cmd_list_->ResourceBarrier(1, &toDw);
            cmd_list_->ClearDepthStencilView(dh0, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
            auto toPsr = MakeTransition(point_shadow_cube_tex_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            cmd_list_->ResourceBarrier(1, &toPsr);
            cmd_list_->Close();
            ID3D12CommandList* lists[] = {cmd_list_.Get()};
            queue_->ExecuteCommandLists(1, lists);
            WaitForGpu();

            point_shadow_srv_index_ = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC psrv{};
            psrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            psrv.Format = DXGI_FORMAT_R32_FLOAT;
            psrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
            psrv.TextureCubeArray.MipLevels = 1;
            psrv.TextureCubeArray.First2DArrayFace = 0;
            psrv.TextureCubeArray.NumCubes = 4;
            D3D12_CPU_DESCRIPTOR_HANDLE psh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            psh.ptr += static_cast<SIZE_T>(point_shadow_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(point_shadow_cube_tex_.Get(), &psrv, psh);
        }

        // 4 contiguous RGBA16F Texture3D surface-cache probes (t32..t35 SRVs + u47..u50 UAVs for direct GPU trace, #145)
        probe_sh_srv_base_ = next_srv_index_; next_srv_index_ += 4u;
        probe_sh_uav_base_ = next_srv_index_; next_srv_index_ += 4u;
        if (!EnsureProbeShTextures(1, 1, 1)) return false;

        std::vector<uint8_t> fontPix;
        int fw = 0, fh = 0;
        BuildFontAtlasR8(fontPix, fw, fh);
        if (!UploadTexture2D(DXGI_FORMAT_R8_UNORM, fw, fh, 1, fontPix.data(), font_tex_, font_srv_index_, true)) return false;
        return FlushPendingDefaultUploads();
    }

    // Issue #156: Lazily upgrade 1x1x24 dummy point-shadow cubemap array to 512x512x24 (25.2 MB) only when point shadows are active!
    bool EnsurePointShadowResources() {
        if (point_shadow_allocated_512_ && point_shadow_cube_tex_) return true;
        if (!device_ || !dsv_heap_ || !srv_heap_ || !cmd_alloc_ || !cmd_list_ || !queue_) return false;
        WaitForGpu();
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC psdesc{};
        psdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        psdesc.Width = 512; psdesc.Height = 512; psdesc.DepthOrArraySize = 24;
        psdesc.MipLevels = 1; psdesc.Format = DXGI_FORMAT_R32_TYPELESS;
        psdesc.SampleDesc.Count = 1;
        psdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE pcv{}; pcv.Format = DXGI_FORMAT_D32_FLOAT; pcv.DepthStencil.Depth = 1.0f;
        ComPtr<ID3D12Resource> new_tex;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &psdesc,
                                                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &pcv,
                                                    IID_PPV_ARGS(&new_tex)))) {
            return false;
        }
        point_shadow_cube_tex_ = std::move(new_tex);
        for (UINT fi = 0; fi < 24u; ++fi) {
            D3D12_DEPTH_STENCIL_VIEW_DESC dsvd{};
            dsvd.Format = DXGI_FORMAT_D32_FLOAT;
            dsvd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
            dsvd.Texture2DArray.FirstArraySlice = fi;
            dsvd.Texture2DArray.ArraySize = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE dh = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
            dh.ptr += static_cast<SIZE_T>(4u + fi) * dsv_step_;
            device_->CreateDepthStencilView(point_shadow_cube_tex_.Get(), &dsvd, dh);
        }
        if (point_shadow_srv_index_ == 0u) point_shadow_srv_index_ = next_srv_index_++;
        D3D12_SHADER_RESOURCE_VIEW_DESC psrv{};
        psrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        psrv.Format = DXGI_FORMAT_R32_FLOAT;
        psrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
        psrv.TextureCubeArray.MipLevels = 1;
        psrv.TextureCubeArray.First2DArrayFace = 0;
        psrv.TextureCubeArray.NumCubes = 4;
        D3D12_CPU_DESCRIPTOR_HANDLE psh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        psh.ptr += static_cast<SIZE_T>(point_shadow_srv_index_) * srv_step_;
        device_->CreateShaderResourceView(point_shadow_cube_tex_.Get(), &psrv, psh);

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        auto toDw = MakeTransition(point_shadow_cube_tex_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        cmd_list_->ResourceBarrier(1, &toDw);
        for (UINT fi = 0; fi < 24u; ++fi) {
            D3D12_CPU_DESCRIPTOR_HANDLE dh = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
            dh.ptr += static_cast<SIZE_T>(4u + fi) * dsv_step_;
            cmd_list_->ClearDepthStencilView(dh, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
        }
        auto toPsr = MakeTransition(point_shadow_cube_tex_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        cmd_list_->ResourceBarrier(1, &toPsr);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        for (int s = 0; s < 4; ++s) pt_shadow_valid_[s] = false;
        point_shadow_allocated_512_ = true;
        return true;
    }

    void RecreateRtReflAoTargets() {
        if (!device_ || !srv_heap_ || width_ <= 0 || height_ <= 0 || !rt_refl_ao_raw_) return;
        const int rt_div = (rt_res_divisor_ >= 4u) ? 4 : 2;
        const int rhw = std::max(1, width_ / rt_div);
        const int rhh = std::max(1, height_ / rt_div);
        CreateUavSrvTex2D(rhw, rhh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_refl_ao_raw_,     rt_refl_ao_raw_srv_, rt_refl_ao_raw_uav_);
        CreateUavSrvTex2D(rhw, rhh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_refl_ao_hist_[0], rt_refl_ao_srv_[0],  rt_refl_ao_uav_[0]);
        CreateUavSrvTex2D(rhw, rhh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_refl_ao_hist_[1], rt_refl_ao_srv_[1],  rt_refl_ao_uav_[1]);
        // Issue #152: Preserve 1/4-res diffuse GI / SVGF history (rt_temporal_valid_) across Low <-> Medium divisor changes!
        rt_refl_ao_valid_ = false;
    }

    static constexpr uint32_t kMaxFramesInFlight = 2u;
    static constexpr uint32_t kTsQueriesPerSlot = 64u;
    static constexpr UINT64 kMaxPersistentRtScratchBytes = 4ull * 1024ull * 1024ull;
    static constexpr UINT64 kMaxPersistentUploadStagingBytes = 4ull * 1024ull * 1024ull;
    // Issue #156 1080p DX12 Peak VRAM Recovery Breakdown (target <= 1,400 MB vs 1,714 MB baseline):
    //   1. Cap persistent RT BLAS/TLAS scratch <= 4 MB (TrimRtScratchBuffers + 32 MB chunk builds):   ~60-124 MB
    //   2. Cap persistent upload staging <= 4 MB + release Frame-1 burst staging after flush:          ~28 MB
    //   3. Lazy VSM 4096x4096 D32 depth atlas + page table + req buffers (when VSM off):               ~68.2 MB
    //   4. Lazy Aux MRT targets (velocity_rt_ 8.3 MB + actor_pick_rt_ 16.6 MB, static Bistro):         ~24.9 MB
    //   5. Lazy sync readback buffers (readback_buf_ 8.3 MB, velocity_rb_ 8.3 MB, pick_rb_ 16.6 MB):   ~33.2 MB
    //   6. Lazy G-Buffer contact sheet (contact_sheet_tex_ 8.3 MB + contact_sheet_rb_ 8.3 MB):         ~16.6 MB
    //   7. Lazy VisBuf targets (sw_depth 8.3 MB + sw_vis 8.3 MB + tiles) & skip HW mesh vis_buf:       ~16.6+ MB
    //   8. Lazy RT direct targets (rt_sun_* 24.9 MB, rt_restir_di_* 41.5 MB) + compact R11G11B10F
    //      sun_direct_rt_ (-8.3 MB) + in-place UAV resolve eliminating hdr_resolve_tmp_ (-16.6 MB):    ~66.4-83.0 MB
    //   9. Lazy 3D Froxel volumetric fog (scatter + accum, when froxels off):                           ~7.1 MB
    //  10. Lazy Sparse SDF GI targets (sparse_gi_uav_tex_ + sparse_gi_ping_tex_):                       ~8.3 MB
    //  11. Lazy 512x512x24 point-shadow cubemap array (1x1x24 dummy at startup):                       ~25.2 MB
    //  12. Right-sized GPU scene upload ring (2 MB default vs 16 MB eager, auto-grows on demand):      ~14.0 MB
    //  13. Lazy RT ReSTIR GI targets (when ReSTIR GI off, 3.1 MB) + RGBA16F probe SH (50% cut) +
    //      static BLAS omits ALLOW_UPDATE (~15-25% BLAS savings) & evicts superseded whole-mesh BLAS.
    //  Net recovery at 1080p: >= 355 MB (offsetting +6.1 MB for half-res rt_prev_depth_/rt_prev_normal_).

    RuntimeDxcCompiler dxc_;
    std::string hlsl_source_;
    std::string shader_cache_path_;
    std::unordered_map<std::string, std::vector<uint8_t>> dxil_mem_cache_;
    std::vector<uint8_t> pso_lib_backing_;
    ComPtr<ID3D12PipelineLibrary> pso_library_;
    std::mutex pso_lib_mtx_;
    bool pso_lib_dirty_ = false;
    bool last_shader_cache_hit_ = false;
    bool debug_layer_enabled_ = false;
    bool gbv_enabled_ = false;
    bool agility_sdk_factory_active_ = false;
    bool typed_uav_load_rgba16f_ = false;
    bool visbuf_pipelines_attempted_ = false;
    bool cloth_hair_pipelines_attempted_ = false;
    bool ocean_pipelines_attempted_ = false;
    bool fluid_pipelines_attempted_ = false;
    bool sparse_gi_pipelines_attempted_ = false;
    bool sdf_gi_pipelines_attempted_ = false;
    bool particle_pipelines_attempted_ = false;
    bool contact_sheet_pipeline_attempted_ = false;
    bool decal_pipeline_attempted_ = false;
    bool substrate_wpo_pipelines_attempted_ = false;
    bool aux_mrt_pipelines_attempted_ = false;
    bool meshlet_pipelines_attempted_ = false;
    bool clouds_pipeline_attempted_ = false;
    bool indirect_cull_pipeline_attempted_ = false;
    bool ldr_fallback_pipelines_attempted_ = false;
    bool point_shadow_pipelines_attempted_ = false;
    bool froxel_pipelines_attempted_ = false;
    bool vsm_mark_pipeline_attempted_ = false;
    bool rt_basic_pipeline_attempted_ = false;

#ifdef __ID3D12SDKConfiguration1_INTERFACE_DEFINED__
    ComPtr<ID3D12DeviceFactory> device_factory_;
#endif
    ComPtr<ID3D12Device> device_;
    ComPtr<ID3D12InfoQueue> info_queue_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> cmd_alloc_;
    ComPtr<ID3D12CommandAllocator> frame_cmd_allocs_[kMaxFramesInFlight];
    ComPtr<ID3D12GraphicsCommandList> cmd_list_;
    ComPtr<ID3D12Fence> fence_;
    HANDLE fence_event_ = nullptr;
    UINT64 fence_val_ = 0;
    UINT64 frame_fence_vals_[kMaxFramesInFlight] = {};
    bool frame_ts_pending_[kMaxFramesInFlight] = {};
    bool frame_ts_sky_ibl_valid_[kMaxFramesInFlight] = {};
    uint64_t frame_ts_seq_[kMaxFramesInFlight] = {};
    uint32_t frame_slot_idx_ = 0u;
    uint64_t submitted_frame_seq_ = 0u;
    std::vector<std::pair<uint64_t, double>> completed_gpu_frames_;
    std::vector<ComPtr<ID3D12Resource>> frame_transient_bufs_[kMaxFramesInFlight];

    ComPtr<ID3D12QueryHeap> ts_query_heap_;
    ComPtr<ID3D12Resource> ts_readback_buf_;
    UINT64 timestamp_freq_ = 0;
    double last_frame_gpu_ms_ = 0.0;

    ComPtr<ID3D12DescriptorHeap> rtv_heap_;
    ComPtr<ID3D12DescriptorHeap> dsv_heap_;
    ComPtr<ID3D12DescriptorHeap> srv_heap_;
    UINT rtv_step_ = 0, dsv_step_ = 0, srv_step_ = 0;
    uint32_t next_srv_index_ = 0;

    ComPtr<ID3D12RootSignature> gfx_root_sig_;
    ComPtr<ID3D12RootSignature> post_root_sig_;
    ComPtr<ID3D12RootSignature> compute_skin_rs_;
    ComPtr<ID3D12RootSignature> indirect_cull_rs_;
    ComPtr<ID3D12RootSignature> particle_sim_rs_;
    ComPtr<ID3D12RootSignature> visbuf_clear_rs_, visbuf_raster_rs_, visbuf_classify_rs_, visbuf_shade_rs_;
    ComPtr<ID3D12RootSignature> visbuf_build_tasks_rs_, visbuf_raster_sm66_rs_, visbuf_shade_sm66_rs_;
    ComPtr<ID3D12CommandSignature> visbuf_dispatch_cmd_sig_;
    ComPtr<ID3D12RootSignature> cloth_rs_, hair_rs_;
    ComPtr<ID3D12RootSignature> ocean_wave_rs_, ocean_fft_rs_;
    ComPtr<ID3D12RootSignature> contact_sheet_rs_, brdf_lut_rs_;
    ComPtr<ID3D12RootSignature> sky_ibl_rs_, sky_atmo_rs_, auto_exp_rs_, hiz_rs_, froxel_rs_;
    // Lazy Phase 1 RT Direct Shadows + ReSTIR DI pipelines (zero synchronous DX12 startup compile cost!)
    bool EnsureRtDirectPipelines() {
        if (rt_direct_rs_ && rt_soft_sun_pso_ && rt_direct_resolve_pso_) return true;
        if (rt_direct_pipelines_attempted_ || !device_ || hlsl_source_.empty()) return false;
        rt_direct_pipelines_attempted_ = true;

        D3D12_STATIC_SAMPLER_DESC csamps[3]{};
        csamps[0] = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_ALL};
        csamps[1] = {D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 1, 0, D3D12_SHADER_VISIBILITY_ALL};
        csamps[2] = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK, 0, D3D12_FLOAT32_MAX, 2, 0, D3D12_SHADER_VISIBILITY_ALL};

        D3D12_DESCRIPTOR_RANGE r[15]{};
        r[0]  = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5,  0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t5 hdr
        r[1]  = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6,  0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t6 normal_rough
        r[2]  = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7,  0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t7 depth
        r[3]  = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 59, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t59 albedo_metal
        r[4]  = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 67, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t67 sun_direct
        r[5]  = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1,  0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t1 shadow_arr
        r[6]  = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 22, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t22 vsm_pt
        r[7]  = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 23, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t23 vsm_atlas
        r[8]  = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 68, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t68 rt_sun_shadow
        r[9]  = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 25, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t25 hist
        r[10] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 69, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t69 restir_res
        r[11] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 70, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // t70 restir_di_tex
        r[12] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 41, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // u41 sun_shadow_uav
        r[13] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 42, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // u42 restir_res_uav
        r[14] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 43, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}; // u43 restir_di_out_uav

        D3D12_ROOT_PARAMETER p[22]{};
        p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[0].Descriptor = {0, 0};   // b0 frame
        p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[1].Descriptor = {7, 0};   // b7 vsm
        p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[2].Descriptor = {29, 0};  // b29 rt_direct
        p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[3].Descriptor = {28, 0};  // t28 tlas
        p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[4].Descriptor = {37, 0};  // t37 meta
        p[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[5].Descriptor = {65, 0};  // t65 geom
        p[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[6].Descriptor = {66, 0};  // t66 restir_lights
        for (int i = 0; i < 15; ++i) {
            p[7 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            p[7 + i].DescriptorTable = {1, &r[i]};
        }
        D3D12_ROOT_SIGNATURE_FLAGS rt_dir_flags = visbuf_sm66_supported_
            ? D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
            : D3D12_ROOT_SIGNATURE_FLAG_NONE;
        D3D12_ROOT_SIGNATURE_DESC rsd{22, p, 3, csamps, rt_dir_flags};
        if (!SerializeRootSig(rsd, rt_direct_rs_)) return false;

        const char* rt_dir_cs_prof = visbuf_sm66_supported_ ? "cs_6_6" : "cs_6_5";
        const std::pair<const char*, const char*> jobs[6] = {
            {"rt_soft_sun_shadow_cs", rt_dir_cs_prof},
            {"rt_soft_sun_shadow_denoise_cs", "cs_6_5"},
            {"rt_restir_di_temporal_cs", rt_dir_cs_prof},
            {"rt_restir_di_spatial_shade_cs", rt_dir_cs_prof},
            {"rt_restir_di_denoise_cs", "cs_6_5"},
            {"rt_direct_resolve_cs", "cs_6_5"},
        };
        PrecompileShadersParallel(hlsl_source_, {jobs[0], jobs[1], jobs[2], jobs[3], jobs[4], jobs[5]});

        ComPtr<ID3D12PipelineState>* outs[6] = {
            std::addressof(rt_soft_sun_pso_), std::addressof(rt_soft_sun_denoise_pso_), std::addressof(rt_restir_di_temp_pso_),
            std::addressof(rt_restir_di_spatial_pso_), std::addressof(rt_restir_di_denoise_pso_), std::addressof(rt_direct_resolve_pso_),
        };
        std::deque<std::vector<uint8_t>> dxil_keep;
        struct PendingRtDirectPso {
            std::string key;
            D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
            ComPtr<ID3D12PipelineState>* out = nullptr;
        };
        std::vector<PendingRtDirectPso> pending;
        pending.reserve(6);
        for (int i = 0; i < 6; ++i) {
            std::vector<uint8_t> csb;
            if (!CompileShaderCached(hlsl_source_, jobs[i].first, jobs[i].second, csb, false) || csb.empty()) continue;
            dxil_keep.push_back(std::move(csb));
            PendingRtDirectPso item;
            item.key = std::string(jobs[i].first) + "|" + jobs[i].second;
            item.desc.pRootSignature = rt_direct_rs_.Get();
            item.desc.CS = {dxil_keep.back().data(), dxil_keep.back().size()};
            item.out = outs[i];
            pending.push_back(std::move(item));
        }
        const unsigned hw_threads = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), static_cast<unsigned>(pending.size())));
        if (hw_threads <= 1u || pending.size() <= 1u) {
            for (auto& item : pending) CreateCachedComputePSO(item.key.c_str(), item.desc, *item.out);
        } else {
            std::atomic<size_t> next_idx{0};
            std::vector<std::thread> workers;
            workers.reserve(hw_threads);
            for (unsigned t = 0; t < hw_threads; ++t) {
                workers.emplace_back([&]() {
                    for (;;) {
                        const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= pending.size()) break;
                        auto& item = pending[idx];
                        CreateCachedComputePSO(item.key.c_str(), item.desc, *item.out);
                    }
                });
            }
            for (auto& th : workers) th.join();
        }

        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto rd = MakeBufferDesc(1024u);
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            if (!rt_direct_cb_[s]) {
                device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                 D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&rt_direct_cb_[s]));
                if (rt_direct_cb_[s]) {
                    void* zp = nullptr;
                    if (SUCCEEDED(rt_direct_cb_[s]->Map(0, nullptr, &zp)) && zp) {
                        std::memset(zp, 0, 1024u);
                        rt_direct_cb_[s]->Unmap(0, nullptr);
                    }
                }
            }
        }
        bool cbs_ok = true;
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) cbs_ok &= (rt_direct_cb_[s] != nullptr);
        return rt_direct_rs_ != nullptr && cbs_ok && rt_direct_resolve_pso_ != nullptr;
    }

    // Issue #156: Split RT direct targets by feature (RT Soft Sun vs ReSTIR DI vs non-typed-UAV fallback hdr_resolve_tmp_)
    bool EnsureRtDirectTargets(bool need_sun, bool need_di, bool need_resolve_tmp) {
        if (!device_ || !srv_heap_ || width_ <= 0 || height_ <= 0) return false;
        const int hw = std::max(1, width_ / 2), hh = std::max(1, height_ / 2);
        bool ok = true;
        if (need_sun && (!rt_sun_raw_ || !rt_sun_denoise_[0] || !rt_sun_denoise_[1])) {
            ok &= CreateUavSrvTex2D(width_, height_, DXGI_FORMAT_R16G16_FLOAT, rt_sun_raw_,        rt_sun_raw_srv_,        rt_sun_raw_uav_);
            ok &= CreateUavSrvTex2D(width_, height_, DXGI_FORMAT_R16G16_FLOAT, rt_sun_denoise_[0], rt_sun_denoise_srv_[0], rt_sun_denoise_uav_[0]);
            ok &= CreateUavSrvTex2D(width_, height_, DXGI_FORMAT_R16G16_FLOAT, rt_sun_denoise_[1], rt_sun_denoise_srv_[1], rt_sun_denoise_uav_[1]);
            rt_sun_hist_valid_ = false;
        }
        if (need_di && (!rt_restir_di_raw_ || !rt_restir_di_res_[0] || !rt_restir_di_denoise_[0])) {
            ok &= CreateUavSrvTex2D(hw,     hh,      DXGI_FORMAT_R32G32B32A32_FLOAT, rt_restir_di_res_[0],     rt_restir_di_res_srv_[0],     rt_restir_di_res_uav_[0]);
            ok &= CreateUavSrvTex2D(hw,     hh,      DXGI_FORMAT_R32G32B32A32_FLOAT, rt_restir_di_res_[1],     rt_restir_di_res_srv_[1],     rt_restir_di_res_uav_[1]);
            ok &= CreateUavSrvTex2D(hw,     hh,      DXGI_FORMAT_R32G32B32A32_FLOAT, rt_restir_di_raw_,        rt_restir_di_raw_srv_,        rt_restir_di_raw_uav_);
            // Note: rt_restir_di_denoise_ stores linear camera distance in .a for temporal disocclusion, so keep RGBA16F when ReSTIR DI is active.
            ok &= CreateUavSrvTex2D(width_, height_, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_restir_di_denoise_[0], rt_restir_di_denoise_srv_[0], rt_restir_di_denoise_uav_[0]);
            ok &= CreateUavSrvTex2D(width_, height_, DXGI_FORMAT_R16G16B16A16_FLOAT, rt_restir_di_denoise_[1], rt_restir_di_denoise_srv_[1], rt_restir_di_denoise_uav_[1]);
            rt_restir_di_hist_valid_ = false;
        }
        if (need_resolve_tmp && !hdr_resolve_tmp_) {
            ok &= CreateUavSrvTex2D(width_, height_, DXGI_FORMAT_R16G16B16A16_FLOAT, hdr_resolve_tmp_, hdr_resolve_tmp_srv_, hdr_resolve_tmp_uav_);
        }
        return ok &&
               (!need_sun || (rt_sun_raw_ && rt_sun_denoise_[0] && rt_sun_denoise_[1])) &&
               (!need_di || (rt_restir_di_res_[0] && rt_restir_di_res_[1] && rt_restir_di_raw_ && rt_restir_di_denoise_[0] && rt_restir_di_denoise_[1])) &&
               (!need_resolve_tmp || hdr_resolve_tmp_ != nullptr);
    }

    static constexpr uint32_t kSrvHeapCapacity = 16384u;
    ComPtr<ID3D12RootSignature> rt_rs_, rt_svgf_rs_, rt_direct_rs_, vsm_mark_rs_, clustered_cull_rs_;
    ComPtr<ID3D12RootSignature> meshlet_cull_rs_, meshlet_hw_rs_, sparse_gi_rs_, fluid_rs_, sdf_gi_rs_, particle_billboard_rs_;

    ComPtr<ID3D12PipelineState> skin_pso_, sky_pso_, decal_pso_, shadow_pso_, shadow_masked_pso_, point_shadow_pso_, point_shadow_masked_pso_;
    ComPtr<ID3D12PipelineState> sky_mrt_pso_, pbr_mrt_opaque_pso_, pbr_mrt_masked_pso_, pbr_mrt_instanced_pso_, pbr_mrt_instanced_masked_pso_, pbr_mrt_translucent_pso_, pbr_wpo_mrt_pso_, pbr_substrate_mrt_pso_;
    ComPtr<ID3D12PipelineState> gtao_pso_, gtao_blur_pso_, viogi_pso_, bloom_thresh_pso_, bloom_down_pso_, bloom_up_pso_, taa_tonemap_pso_;
    ComPtr<ID3D12PipelineState> clouds_3d_pso_, fluid_comp_pso_, sdf_gi_pso_, particle_billboard_pso_;
    ComPtr<ID3D12PipelineState> rt_basic_pso_, rt_multibounce_pso_, rt_refl_ao_pso_, rt_refl_ao_denoise_pso_, rt_restir_temporal_pso_, rt_restir_spatial_pso_, rt_svgf_temporal_pso_, rt_svgf_atrous_pso_, rt_copy_gbuffer_history_pso_;
    ComPtr<ID3D12PipelineState> rt_soft_sun_pso_, rt_soft_sun_denoise_pso_, rt_restir_di_temp_pso_, rt_restir_di_spatial_pso_, rt_restir_di_denoise_pso_, rt_direct_resolve_pso_;
    bool rt_direct_pipelines_attempted_ = false;
    ComPtr<ID3D12PipelineState> vsm_mark_pso_, clustered_cull_pso_, meshlet_cull_pso_, meshlet_hw_pso_;
    ComPtr<ID3D12PipelineState> pbr_opaque_pso_, pbr_instanced_pso_, pbr_translucent_pso_, aux_mrt_pso_, aux_mrt_skin_pso_, hud_pso_;
    ComPtr<ID3D12PipelineState> indirect_cull_pso_, particle_sim_pso_;
    ComPtr<ID3D12PipelineState> visbuf_clear_pso_, visbuf_sw_raster_pso_, visbuf_classify_pso_, visbuf_shade_pso_;
    ComPtr<ID3D12PipelineState> visbuf_build_tasks_pso_, visbuf_sw_raster_sm66_pso_, visbuf_shade_sm66_pso_;
    ComPtr<ID3D12PipelineState> cloth_predict_pso_, cloth_solve_pso_, cloth_apply_pso_, hair_sim_pso_;
    ComPtr<ID3D12PipelineState> ocean_wave_pso_, ocean_fft_spec_pso_, ocean_fft_pass_pso_, ocean_fft_final_pso_;
    ComPtr<ID3D12PipelineState> fluid_inject_pso_, fluid_advect_pso_, fluid_div_pso_, fluid_jacobi_pso_, fluid_project_pso_;
    ComPtr<ID3D12PipelineState> sparse_gi_pso_, sparse_atrous_pso_, contact_sheet_pso_, brdf_lut_pso_;
    ComPtr<ID3D12PipelineState> sky_bake_pso_, sky_prefilter_pso_, sky_trans_pso_, sky_ms_pso_, sky_aerial_pso_, ae_hist_pso_, ae_adapt_pso_, hiz_mip0_pso_, hiz_down_pso_, froxel_inject_pso_, froxel_integrate_pso_;

    struct RecordedTsPass { const char* name; uint32_t q_start; uint32_t q_end; };
    std::vector<RecordedTsPass> frame_ts_passes_slot_[kMaxFramesInFlight];
    bool last_use_hdr_post_ = false;
    bool brdf_lut_baked_ = false;
    bool sky_atmo_static_luts_baked_ = false;
    bool sky_aerial_lut_valid_ = false;
    float last_aerial_sun_dir_[4] = {};
    float last_aerial_sun_color_[4] = {};
    float last_aerial_sky_color_[3] = {};
    float last_aerial_cam_pos_[3] = {};
    float last_aerial_inv_vp_[16] = {};
    bool sky_ibl_valid_ = false;
    bool last_ibl_sun_valid_ = false;
    float last_ibl_sun_[10] = {};
    uint32_t rt_res_divisor_ = 2u;
    GpuRtDispatchLimits rt_dispatch_limits_{};
    uint32_t taa_hist_idx_ = 0;
    bool taa_history_valid_ = false;
    bool rt_temporal_valid_ = false;
    bool rt_restir_valid_ = false;
    bool rt_refl_ao_valid_ = false;
    bool rt_prev_gbuf_valid_ = false;
    uint32_t adapter_vendor_id_ = 0u;
    uint32_t dxr_tier_ = 0u;
    bool is_warp_adapter_ = false;
    bool last_rt_pass_enabled_ = false;
    uint32_t last_rt_internal_w_ = 0u;
    uint32_t last_rt_internal_h_ = 0u;
    uint32_t rt_restir_idx_ = 0;
    uint32_t rt_svgf_idx_ = 0;
    uint32_t rt_refl_ao_idx_ = 0;

    ComPtr<IDXGISwapChain4> swapchain_;
    ComPtr<ID3D12Resource> shadow_arr_tex_, point_shadow_cube_tex_, probe_sh_tex_[4];
    ComPtr<ID3D12Resource> brdf_lut_tex_, sky_ibl_cube_tex_, sky_ibl_src_cube_;
    ComPtr<ID3D12Resource> sky_trans_lut_tex_, sky_ms_lut_tex_, sky_aerial_lut_tex_;
    ComPtr<ID3D12Resource> scene_color_copy_, scene_depth_copy_;
    ComPtr<ID3D12Resource> froxel_scatter_tex_, froxel_accum_tex_, hiz_tex_;
    ComPtr<ID3D12Resource> ae_hist_buf_, ae_state_buf_;
    ComPtr<ID3D12Resource> rt_tlas_, rt_tlas_scratch_, rt_tlas_inst_buf_, rt_blas_scratch_, rt_inst_meta_buf_, rt_inst_geom_buf_;
    ComPtr<ID3D12Resource> restir_lights_buf_[kMaxFramesInFlight], rt_direct_cb_[kMaxFramesInFlight];
    UINT64 rt_tlas_cap_ = 0, rt_tlas_scratch_cap_ = 0, rt_tlas_inst_cap_ = 0, rt_inst_meta_cap_ = 0, rt_inst_geom_cap_ = 0, rt_blas_scratch_cap_ = 0;
    ComPtr<ID3D12Resource> upload_staging_buf_;
    UINT64 upload_staging_cap_ = 0;
    std::vector<PendingDefaultUploadDX12> pending_default_uploads_;
    std::vector<uint8_t> pending_upload_bytes_;
    std::vector<PendingTexUploadDX12> pending_tex_uploads_;
    UINT64 pending_tex_staging_bytes_ = 0u;
    uint32_t restir_lights_cap_[kMaxFramesInFlight] = {};
    bool restir_lights_dirty_[kMaxFramesInFlight] = {};
    std::vector<GpuClusteredLight> restir_lights_cpu_;
    uint32_t restir_light_count_ = 0u;
    bool restir_lights_explicit_ = false;
    bool rt_tlas_has_masked_ = false;
    float rt_sun_tan_half_angle_ = 0.00480f; // tan(0.275 deg) ~= 0.55 deg physical sun disc
    bool rt_sun_hist_valid_ = false;
    uint32_t rt_sun_hist_idx_ = 0u;
    bool rt_restir_di_hist_valid_ = false;
    uint32_t rt_restir_di_hist_idx_ = 0u;
    std::unordered_map<Uuid7, ComPtr<ID3D12Resource>> rt_blas_cache_;
    std::unordered_map<Uuid7, bool> rt_blas_updatable_;
    std::unordered_map<RtSubmeshKeyDX12, ComPtr<ID3D12Resource>, RtSubmeshKeyDX12Hash> rt_submesh_blas_cache_;
    std::unordered_map<RtSubmeshKeyDX12, bool, RtSubmeshKeyDX12Hash> rt_submesh_blas_updatable_;
    GpuBlasRefitStats last_blas_refit_stats_{};
    ComPtr<ID3D12Resource> rt_raw_tex_, rt_restir_hist_[2], rt_restir_spatial_tex_, rt_svgf_hist_[2], rt_svgf_moments_[2], rt_svgf_ping_tex_, rt_refl_ao_raw_, rt_refl_ao_hist_[2];
    ComPtr<ID3D12Resource> rt_prev_depth_, rt_prev_normal_;
    ComPtr<ID3D12Resource> rt_sun_raw_, rt_sun_denoise_[2], rt_restir_di_res_[2], rt_restir_di_raw_, rt_restir_di_denoise_[2], hdr_resolve_tmp_;
    ComPtr<ID3D12Resource> hdr_color_, hdr_post_, sun_direct_rt_, gtao_raw_, gtao_blur_, bloom_m0_, bloom_m1_, bloom_m2_, taa_hist_[2];
    ComPtr<ID3D12Resource> normal_rough_, albedo_metal_rt_, velocity_rt_, actor_pick_rt_;
    ComPtr<ID3D12Resource> offscreen_color_, offscreen_depth_;
    ComPtr<ID3D12Resource> readback_buf_, velocity_rb_, pick_rb_;
    ComPtr<ID3D12Resource> contact_sheet_tex_, contact_sheet_rb_;
    struct VisBufPoolAlloc {
        uint32_t vert_off = 0;
        uint32_t meshlet_off = 0;
        uint32_t mvert_off = 0;
        uint32_t mtri_off = 0;
        uint32_t meshlet_count = 0;
        uint32_t vert_count = 0;
        uint64_t last_used_frame = 0;
    };

    void UpdateBufferSrvInPlace(UINT& slot, ID3D12Resource* buf, uint32_t num_elems, uint32_t stride) {
        if (!device_ || !srv_heap_ || !buf || num_elems == 0u) return;
        if (slot == UINT_MAX) {
            if (next_srv_index_ >= kSrvHeapCapacity) return;
            slot = next_srv_index_++;
        }
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Format = DXGI_FORMAT_UNKNOWN;
        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        srv.Buffer.FirstElement = 0;
        srv.Buffer.NumElements = num_elems;
        srv.Buffer.StructureByteStride = stride;
        D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(slot) * srv_step_;
        device_->CreateShaderResourceView(buf, &srv, h);
    }

    bool GrowDefaultPoolBuffer(ComPtr<ID3D12Resource>& buf, uint32_t& cap, uint32_t needed,
                               uint32_t stride, uint32_t used, UINT& srv_slot, uint32_t& out_allocs) {
        if (buf && needed <= cap) return true;
        uint32_t new_cap = std::max<uint32_t>(cap > 0u ? cap * 2u : 1024u, needed);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rd = MakeBufferDesc(static_cast<UINT64>(new_cap) * stride);
        ComPtr<ID3D12Resource> new_buf;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                    (buf && used > 0u) ? D3D12_RESOURCE_STATE_COPY_DEST
                                                                       : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                    nullptr, IID_PPV_ARGS(&new_buf)))) {
            return false;
        }
        if (buf && used > 0u && cmd_alloc_ && cmd_list_ && queue_) {
            cmd_alloc_->Reset();
            cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
            D3D12_RESOURCE_BARRIER pre = MakeTransition(buf.Get(),
                                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                                        D3D12_RESOURCE_STATE_COPY_SOURCE);
            cmd_list_->ResourceBarrier(1, &pre);
            cmd_list_->CopyBufferRegion(new_buf.Get(), 0u, buf.Get(), 0u, static_cast<UINT64>(used) * stride);
            D3D12_RESOURCE_BARRIER post = MakeTransition(new_buf.Get(),
                                                         D3D12_RESOURCE_STATE_COPY_DEST,
                                                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            cmd_list_->ResourceBarrier(1, &post);
            cmd_list_->Close();
            ID3D12CommandList* lists[] = {cmd_list_.Get()};
            queue_->ExecuteCommandLists(1, lists);
            WaitForGpu();
        }
        buf = std::move(new_buf);
        cap = new_cap;
        UpdateBufferSrvInPlace(srv_slot, buf.Get(), cap, stride);
        out_allocs++;
        return true;
    }

    bool EnsureVisBufMeshInPool(const Uuid7& mesh_id, CachedDX12Meshlet& cm,
                                VisBufPoolAlloc& out_alloc, uint32_t& out_allocs) {
        auto it = vb_mesh_pool_allocs_.find(mesh_id);
        if (it != vb_mesh_pool_allocs_.end()) {
            it->second.last_used_frame = vb_frame_seq_;
            out_alloc = it->second;
            return true;
        }
        // Issue #156/#146: Lazily unpack VisBuf float4 vertex & u32 triangle arrays on first VisBuf use
        if (cm.verts.empty() && !cm.cpu.lod_positions.empty()) {
            cm.verts.resize(cm.cpu.lod_positions.size());
            for (size_t i = 0; i < cm.cpu.lod_positions.size(); ++i) {
                const auto& p = cm.cpu.lod_positions[i];
                const auto n = (i < cm.cpu.lod_normals.size()) ? cm.cpu.lod_normals[i] : FVector3f(0.f, 0.f, 1.f);
                const auto uv = (i < cm.cpu.lod_uvs.size()) ? cm.cpu.lod_uvs[i] : FVector2f(0.f, 0.f);
                const auto c = (i < cm.cpu.lod_colors.size()) ? cm.cpu.lod_colors[i] : FColor(255, 255, 255, 255);
                cm.verts[i].pos_u[0] = p.X; cm.verts[i].pos_u[1] = p.Y; cm.verts[i].pos_u[2] = p.Z; cm.verts[i].pos_u[3] = uv.X;
                cm.verts[i].norm_v[0] = n.X; cm.verts[i].norm_v[1] = n.Y; cm.verts[i].norm_v[2] = n.Z; cm.verts[i].norm_v[3] = uv.Y;
                cm.verts[i].color[0] = c.R / 255.f; cm.verts[i].color[1] = c.G / 255.f; cm.verts[i].color[2] = c.B / 255.f; cm.verts[i].color[3] = c.A / 255.f;
            }
        }
        if (cm.mtris_u32.empty() && !cm.cpu.meshlet_triangles.empty()) {
            cm.mtris_u32.resize(cm.cpu.meshlet_triangles.size());
            for (size_t i = 0; i < cm.cpu.meshlet_triangles.size(); ++i) {
                cm.mtris_u32[i] = cm.cpu.meshlet_triangles[i];
            }
        }
        const uint32_t vc = static_cast<uint32_t>(cm.verts.size());
        const uint32_t mc = static_cast<uint32_t>(cm.cpu.meshlets.size());
        const uint32_t mvc = static_cast<uint32_t>(cm.cpu.meshlet_vertices.size());
        const uint32_t mtc = static_cast<uint32_t>(cm.mtris_u32.size());
        if (vc == 0u || mc == 0u || mvc == 0u || mtc == 0u) return false;

        // Issue #157: Drain in-flight frames before mutating/resizing shared DEFAULT VisBuf pool buffers
        WaitForGpu();

        if (!GrowDefaultPoolBuffer(vb_pool_verts_, vb_pool_verts_cap_, vb_pool_verts_count_ + vc,
                                   sizeof(VisBufVertexData), vb_pool_verts_count_, vb_srv_verts_, out_allocs) ||
            !GrowDefaultPoolBuffer(vb_pool_meshlets_, vb_pool_meshlets_cap_, vb_pool_meshlets_count_ + mc,
                                   sizeof(FVioMeshlet), vb_pool_meshlets_count_, vb_srv_meshlets_, out_allocs) ||
            !GrowDefaultPoolBuffer(vb_pool_mverts_, vb_pool_mverts_cap_, vb_pool_mverts_count_ + mvc,
                                   sizeof(uint32_t), vb_pool_mverts_count_, vb_srv_mverts_, out_allocs) ||
            !GrowDefaultPoolBuffer(vb_pool_mtris_, vb_pool_mtris_cap_, vb_pool_mtris_count_ + mtc,
                                   sizeof(uint32_t), vb_pool_mtris_count_, vb_srv_mtris_, out_allocs)) {
            return false;
        }

        // Batch all 4 new mesh spans into a single staging upload -> DEFAULT VRAM copy
        const UINT64 v_bytes  = static_cast<UINT64>(vc)  * sizeof(VisBufVertexData);
        const UINT64 m_bytes  = static_cast<UINT64>(mc)  * sizeof(FVioMeshlet);
        const UINT64 mv_bytes = static_cast<UINT64>(mvc) * sizeof(uint32_t);
        const UINT64 mt_bytes = static_cast<UINT64>(mtc) * sizeof(uint32_t);
        const UINT64 off_v  = 0u;
        const UINT64 off_m  = (off_v  + v_bytes  + 15u) & ~15u;
        const UINT64 off_mv = (off_m  + m_bytes  + 15u) & ~15u;
        const UINT64 off_mt = (off_mv + mv_bytes + 15u) & ~15u;
        const UINT64 total_bytes = off_mt + mt_bytes;

        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto srd = MakeBufferDesc(std::max<UINT64>(total_bytes, 16u));
        ComPtr<ID3D12Resource> staging;
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &srd,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                    IID_PPV_ARGS(&staging)))) {
            return false;
        }
        uint8_t* sp = nullptr;
        if (FAILED(staging->Map(0, nullptr, reinterpret_cast<void**>(&sp))) || !sp) return false;
        std::memcpy(sp + off_v,  cm.verts.data(),                static_cast<size_t>(v_bytes));
        std::memcpy(sp + off_m,  cm.cpu.meshlets.data(),         static_cast<size_t>(m_bytes));
        std::memcpy(sp + off_mv, cm.cpu.meshlet_vertices.data(), static_cast<size_t>(mv_bytes));
        std::memcpy(sp + off_mt, cm.mtris_u32.data(),            static_cast<size_t>(mt_bytes));
        staging->Unmap(0, nullptr);

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        D3D12_RESOURCE_BARRIER pre[4] = {
            MakeTransition(vb_pool_verts_.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
            MakeTransition(vb_pool_meshlets_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
            MakeTransition(vb_pool_mverts_.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
            MakeTransition(vb_pool_mtris_.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST)
        };
        cmd_list_->ResourceBarrier(4, pre);
        cmd_list_->CopyBufferRegion(vb_pool_verts_.Get(),    static_cast<UINT64>(vb_pool_verts_count_)    * sizeof(VisBufVertexData), staging.Get(), off_v,  v_bytes);
        cmd_list_->CopyBufferRegion(vb_pool_meshlets_.Get(), static_cast<UINT64>(vb_pool_meshlets_count_) * sizeof(FVioMeshlet),      staging.Get(), off_m,  m_bytes);
        cmd_list_->CopyBufferRegion(vb_pool_mverts_.Get(),   static_cast<UINT64>(vb_pool_mverts_count_)   * sizeof(uint32_t),         staging.Get(), off_mv, mv_bytes);
        cmd_list_->CopyBufferRegion(vb_pool_mtris_.Get(),    static_cast<UINT64>(vb_pool_mtris_count_)    * sizeof(uint32_t),         staging.Get(), off_mt, mt_bytes);
        D3D12_RESOURCE_BARRIER post[4] = {
            MakeTransition(vb_pool_verts_.Get(),    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            MakeTransition(vb_pool_meshlets_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            MakeTransition(vb_pool_mverts_.Get(),   D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            MakeTransition(vb_pool_mtris_.Get(),    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
        };
        cmd_list_->ResourceBarrier(4, post);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        out_allocs++;

        out_alloc.vert_off = vb_pool_verts_count_;
        out_alloc.meshlet_off = vb_pool_meshlets_count_;
        out_alloc.mvert_off = vb_pool_mverts_count_;
        out_alloc.mtri_off = vb_pool_mtris_count_;
        out_alloc.meshlet_count = mc;
        out_alloc.vert_count = vc;
        out_alloc.last_used_frame = vb_frame_seq_;
        vb_pool_verts_count_ += vc;
        vb_pool_meshlets_count_ += mc;
        vb_pool_mverts_count_ += mvc;
        vb_pool_mtris_count_ += mtc;
        vb_mesh_pool_allocs_[mesh_id] = out_alloc;
        return true;
    }

    bool EnsureVisBufFrameBuffers(uint32_t slot, uint32_t draw_count, uint32_t cand_meshlets, uint32_t& out_allocs) {
        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        if (!vb_cb_buf_[slot]) {
            auto cbrd = MakeBufferDesc((sizeof(VisBufCBData) + 255u) & ~255u);
            if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &cbrd,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                        IID_PPV_ARGS(&vb_cb_buf_[slot])))) return false;
            void* mp = nullptr;
            if (FAILED(vb_cb_buf_[slot]->Map(0, nullptr, &mp)) || !mp) return false;
            vb_cb_mapped_[slot] = static_cast<uint8_t*>(mp);
            out_allocs++;
        }
        if (!vb_draws_buf_[slot] || draw_count > vb_draws_cap_[slot]) {
            if (vb_draws_buf_[slot] && vb_draws_mapped_[slot]) vb_draws_buf_[slot]->Unmap(0, nullptr);
            vb_draws_buf_[slot].Reset(); vb_draws_mapped_[slot] = nullptr;
            uint32_t new_cap = std::max<uint32_t>(vb_draws_cap_[slot] > 0u ? vb_draws_cap_[slot] * 2u : 256u, draw_count);
            auto drd = MakeBufferDesc(static_cast<UINT64>(new_cap) * sizeof(VisBufDrawDescData));
            if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &drd,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                        IID_PPV_ARGS(&vb_draws_buf_[slot])))) return false;
            void* mp = nullptr;
            if (FAILED(vb_draws_buf_[slot]->Map(0, nullptr, &mp)) || !mp) return false;
            vb_draws_mapped_[slot] = static_cast<uint8_t*>(mp);
            vb_draws_cap_[slot] = new_cap;
            UpdateBufferSrvInPlace(vb_srv_draws_[slot], vb_draws_buf_[slot].Get(), vb_draws_cap_[slot], sizeof(VisBufDrawDescData));
            out_allocs++;
        }
        if (!vb_tasks_buf_ || cand_meshlets > vb_tasks_cap_) {
            if (vb_tasks_buf_) WaitForGpu();
            uint32_t new_cap = std::max<uint32_t>(vb_tasks_cap_ > 0u ? vb_tasks_cap_ * 2u : 8192u, cand_meshlets);
            auto trd = MakeBufferDesc(static_cast<UINT64>(new_cap) * sizeof(VisBufSwTaskData),
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &trd,
                                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                        IID_PPV_ARGS(&vb_tasks_buf_)))) return false;
            vb_tasks_cap_ = new_cap;
            UpdateBufferSrvInPlace(vb_srv_tasks_, vb_tasks_buf_.Get(), vb_tasks_cap_, sizeof(VisBufSwTaskData));
            out_allocs++;
        }
        return true;
    }

    ComPtr<ID3D12Resource> visbuf_sw_depth_, visbuf_sw_vis_, visbuf_tiles_, visbuf_stats_buf_;
    ComPtr<ID3D12Resource> vb_zero_stats_buf_, vb_indirect_args_buf_, vb_init_indirect_buf_;
    ComPtr<ID3D12Resource> visbuf_stats_rb_[2];
    uint32_t* visbuf_stats_mapped_[2] = {nullptr, nullptr};
    uint64_t visbuf_stats_fence_[2] = {0, 0};
    bool visbuf_stats_pending_[2] = {false, false};
    uint32_t visbuf_stats_ring_idx_ = 0;

    ComPtr<ID3D12Resource> vb_cb_buf_[kMaxFramesInFlight], vb_draws_buf_[kMaxFramesInFlight], vb_tasks_buf_;
    uint8_t* vb_cb_mapped_[kMaxFramesInFlight] = {};
    uint8_t* vb_draws_mapped_[kMaxFramesInFlight] = {};
    uint32_t vb_draws_cap_[kMaxFramesInFlight] = {}, vb_tasks_cap_ = 0;
    ComPtr<ID3D12Resource> vb_pool_verts_, vb_pool_meshlets_, vb_pool_mverts_, vb_pool_mtris_;
    uint32_t vb_pool_verts_cap_ = 0, vb_pool_verts_count_ = 0;
    uint32_t vb_pool_meshlets_cap_ = 0, vb_pool_meshlets_count_ = 0;
    uint32_t vb_pool_mverts_cap_ = 0, vb_pool_mverts_count_ = 0;
    uint32_t vb_pool_mtris_cap_ = 0, vb_pool_mtris_count_ = 0;
    uint32_t vb_pool_compactions_ = 0u;
    uint32_t vb_pool_stale_erases_ = 0u;
    uint64_t vb_frame_seq_ = 0u;
    ComPtr<ID3D12CommandQueue> async_compute_queue_;
    ComPtr<ID3D12CommandAllocator> async_compute_alloc_[kMaxFramesInFlight];
    ComPtr<ID3D12GraphicsCommandList> async_compute_cmd_list_;
    ComPtr<ID3D12Fence> async_compute_fence_;
    ComPtr<ID3D12Resource> async_cluster_cb_[kMaxFramesInFlight];
    uint64_t async_compute_fence_val_ = 0u;
    uint64_t async_compute_slot_fence_[kMaxFramesInFlight] = {};
    UINT vb_srv_draws_[kMaxFramesInFlight] = {UINT_MAX, UINT_MAX};
    UINT vb_srv_tasks_ = UINT_MAX, vb_srv_meshlets_ = UINT_MAX;
    UINT vb_srv_mverts_ = UINT_MAX, vb_srv_mtris_ = UINT_MAX, vb_srv_verts_ = UINT_MAX;
    std::unordered_map<Uuid7, VisBufPoolAlloc> vb_mesh_pool_allocs_;
    std::vector<VisBufDrawDescData> vb_draw_list_scratch_;

    ComPtr<ID3D12Resource> gpu_scene_buf_, gpu_scene_upload_ring_;
    uint8_t* gpu_scene_ring_mapped_ = nullptr;
    UINT64 gpu_scene_ring_size_ = 0, gpu_scene_ring_head_ = 0;
    uint32_t gpu_scene_capacity_ = 0;
    UINT gpu_scene_srv_index_ = UINT_MAX;
    GpuSceneRingStats last_gpu_scene_stats_{};
    ComPtr<ID3D12Resource> fluid_dens_tex_, fluid_dens_b_, fluid_vel_tex_, fluid_vel_b_, fluid_div_tex_, fluid_pres_tex_, fluid_pres_b_;
    ComPtr<ID3D12Resource> sparse_brick_table_buf_, sparse_brick_pool_buf_, sparse_probes_buf_, sparse_hash_buf_, sparse_probe_idx_buf_, sparse_gi_uav_tex_, sparse_gi_ping_tex_;
    ComPtr<ID3D12Resource> global_sdf_tex_, vt_page_table_tex_, vt_phys_atlas_tex_, gpu_particles_buf_;
    ComPtr<ID3D12Resource> clustered_lights_buf_, cluster_grid_buf_, cluster_indices_buf_;
    ComPtr<ID3D12Resource> vsm_page_table_tex_, vsm_physical_atlas_, vsm_page_req_buf_, vsm_zero_req_buf_;
    ComPtr<ID3D12Resource> vsm_pt_staging_[kMaxFramesInFlight], vsm_page_req_rb_[kMaxFramesInFlight];
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT vsm_pt_fp_{};
    ComPtr<ID3D12Resource> vsm_cb_[kMaxFramesInFlight], vsm_page_vp_cb_[kMaxFramesInFlight];
    ComPtr<ID3D12Resource> svgf_cb_ring_[kMaxFramesInFlight], post_ext_cb_ring_[kMaxFramesInFlight], meshlet_cull_cb_[kMaxFramesInFlight];
    uint32_t meshlet_cull_cb_cap_[kMaxFramesInFlight] = {};
    ComPtr<ID3D12Resource> cluster_info_cb_[kMaxFramesInFlight], clouds_cb_[kMaxFramesInFlight], fluid_vol_cb_[kMaxFramesInFlight];
    ComPtr<ID3D12Resource> sdf_gi_cb_[kMaxFramesInFlight], sparse_sdf_cb_, sparse_atrous_cb_ring_[kMaxFramesInFlight], substrate_wpo_cb_[kMaxFramesInFlight];
    ComPtr<ID3D12Resource> frame_cb_[kMaxFramesInFlight], mpc_cb_[kMaxFramesInFlight], ibl_cb_;
    ComPtr<ID3D12Resource> point_shadow_cb_[kMaxFramesInFlight], surface_cache_cb_[kMaxFramesInFlight];
    ComPtr<ID3D12Resource> draw_cb_ring_[kMaxFramesInFlight], pick_cb_ring_[kMaxFramesInFlight], pt_face_cb_[kMaxFramesInFlight];
    UINT64 draw_cb_ring_bytes_[kMaxFramesInFlight] = {}, pick_cb_ring_bytes_[kMaxFramesInFlight] = {};
    ComPtr<ID3D12Resource> inst_buf_ring_[kMaxFramesInFlight], hud_vb_ring_[kMaxFramesInFlight];
    UINT64 inst_buf_cap_[kMaxFramesInFlight] = {}, hud_vb_cap_[kMaxFramesInFlight] = {};
    bool point_shadow_cb_dirty_[kMaxFramesInFlight] = {};
    bool mpc_cb_dirty_[kMaxFramesInFlight] = {};
    bool surface_cache_cb_dirty_[kMaxFramesInFlight] = {};
    bool sdf_gi_cb_dirty_[kMaxFramesInFlight] = {};
    bool vsm_cb_dirty_[kMaxFramesInFlight] = {};
    bool vsm_cb_cpu_valid_ = false;
    SubstrateWpoCBData substrate_wpo_data_{};
    SurfaceCacheCBData surface_cache_cb_cpu_{};
    SdfGiCBData sdf_gi_cb_cpu_{};
    VsmClipmapCBData vsm_cb_cpu_{};
    uint64_t frame_count_ = 0;
    uint32_t gpu_particle_count_ = 0;
    bool vsm_req_rb_valid_[kMaxFramesInFlight] = {};
    UINT64 vsm_req_rb_fence_[kMaxFramesInFlight] = {};
    uint32_t vsm_last_written_slot_ = UINT_MAX;
    // Reusable per-frame CPU scratch buffers (zero per-frame heap allocations, Issue #157)
    std::vector<uint32_t> scratch_draw_albedo_srv_;
    std::vector<uint32_t> scratch_draw_norm_srv_;
    std::vector<uint32_t> scratch_draw_rough_srv_;
    std::vector<uint8_t> scratch_draw_albedo_srgb_;
    std::vector<uint8_t> scratch_draw_visible_;
    std::vector<uint32_t> scratch_draw_ml_cb_slot_;
    std::vector<size_t> scratch_draw_inst_offsets_;
    std::vector<GpuMat4> scratch_inst_mats_;
    std::vector<HudVertexGpu> scratch_hud_verts_;
    FVioVirtualShadowMap vsm_;
    std::unordered_map<VsmCasterKeyDX12, VsmCasterRecordDX12, VsmCasterKeyDX12Hash> vsm_caster_cache_;
    bool vsm_caster_baseline_valid_ = false;
    bool prev_cam_stationary_ = false;
    std::array<uint8_t, FVioVirtualShadowMap::kMaxPhysicalPages> vsm_phys_rendered_{};
    bool vsm_has_unrendered_ = false;
    struct VsmShadowDrawDX12 {
        D3D12_VERTEX_BUFFER_VIEW vbv;
        D3D12_INDEX_BUFFER_VIEW ibv;
        uint32_t icount;
        uint32_t fidx;
        uint32_t asrv;
        size_t draw_idx;
        float bound_origin[3];
        float bound_radius;
        bool use_m;
    };
    std::vector<uint32_t> vsm_reqs_;
    std::vector<FVioVsmDirtyPage> vsm_req_unrendered_;
    std::vector<FVioVsmDirtyPage> vsm_other_unrendered_;
    std::vector<uint32_t> vsm_upload_pt_;
    std::vector<VsmShadowDrawDX12> vsm_draws_;
    bool pt_shadow_valid_[4] = {false, false, false, false};
    uint64_t pt_shadow_slot_sig_[4] = {0u, 0u, 0u, 0u};
    float last_pt_shadow_pos_radius_[4][4] = {};
    bool csm_valid_[3] = {false, false, false};
    uint64_t csm_cache_sig_[3] = {0u, 0u, 0u};
    uint64_t csm_small_cache_sig_[3] = {0u, 0u, 0u};
    std::vector<uint64_t> dedup_caster_keys_;
    std::vector<uint64_t> dedup_small_keys_;
    GpuMat4 last_csm_vp_[3] = {};

    ComPtr<ID3D12Resource> white_tex_, flat_normal_tex_, font_tex_, default_depth_tex_, default_r32u_tex_, zero_rgba8_tex_, zero_hdr_tex_, default_3d_tex_;
    uint32_t white_srv_index_ = 0, flat_normal_srv_index_ = 0, shadow_srv_index_ = 0, default_r32u_srv_index_ = 0;
    bool point_shadow_allocated_512_ = false;
    uint32_t active_recording_slot_ = UINT_MAX;
    uint32_t zero_rgba8_srv_index_ = 0, zero_hdr_srv_index_ = 0, default_3d_srv_index_ = 0;
    uint32_t offscreen_color_srv_index_ = 0, velocity_srv_index_ = 0, contact_sheet_uav_ = 0;
    uint32_t global_sdf_srv_index_ = 0, vt_page_srv_index_ = 0, vt_atlas_srv_index_ = 0;
    uint32_t vsm_page_table_srv_index_ = 0, vsm_atlas_srv_index_ = 0;
    uint32_t rt_raw_srv_ = 0, rt_raw_uav_ = 0, rt_restir_srv_[2] = {}, rt_restir_uav_[2] = {};
    uint32_t rt_restir_sp_srv_ = 0, rt_restir_sp_uav_ = 0;
    uint32_t rt_svgf_srv_[2] = {}, rt_svgf_uav_[2] = {}, rt_svgf_mom_srv_[2] = {}, rt_svgf_mom_uav_[2] = {};
    uint32_t rt_svgf_ping_srv_ = 0, rt_svgf_ping_uav_ = 0;
    uint32_t rt_refl_ao_raw_srv_ = 0, rt_refl_ao_raw_uav_ = 0, rt_refl_ao_srv_[2] = {}, rt_refl_ao_uav_[2] = {};
    uint32_t rt_prev_depth_srv_ = 0, rt_prev_depth_uav_ = 0, rt_prev_normal_srv_ = 0, rt_prev_normal_uav_ = 0;
    uint32_t sun_direct_srv_index_ = 0;
    uint32_t rt_sun_raw_srv_ = 0, rt_sun_raw_uav_ = 0, rt_sun_denoise_srv_[2] = {}, rt_sun_denoise_uav_[2] = {};
    uint32_t rt_restir_di_res_srv_[2] = {}, rt_restir_di_res_uav_[2] = {};
    uint32_t rt_restir_di_raw_srv_ = 0, rt_restir_di_raw_uav_ = 0, rt_restir_di_denoise_srv_[2] = {}, rt_restir_di_denoise_uav_[2] = {};
    uint32_t hdr_resolve_tmp_srv_ = 0, hdr_resolve_tmp_uav_ = 0;
    uint32_t sparse_gi_srv_ = 0, sparse_gi_uav_ = 0, sparse_gi_ping_srv_ = 0, sparse_gi_ping_uav_ = 0;
    uint32_t fluid_dens_srv_[2] = {}, fluid_dens_uav_[2] = {}, fluid_vel_srv_[2] = {}, fluid_vel_uav_[2] = {};
    uint32_t fluid_div_srv_ = 0, fluid_div_uav_ = 0, fluid_pres_srv_[2] = {}, fluid_pres_uav_[2] = {};
    uint32_t font_srv_index_ = 0, ibl_srv_index_ = 0, ibl_src_srv_index_ = 0, ibl_src_uav_index_ = 0, ibl_mip_uav_indices_[5] = {};
    uint32_t brdf_srv_index_ = 0, brdf_uav_index_ = 0, hdr_uav_index_ = 0, hdr_srv_index_ = 0;
    uint32_t sky_atmo_srv_base_ = 0, sky_atmo_uav_base_ = 0;
    uint32_t scene_color_copy_srv_ = 0, scene_depth_copy_srv_ = 0;
    uint32_t normal_rough_srv_index_ = 0, albedo_metal_srv_index_ = 0, hdr_post_srv_index_ = 0, gtao_raw_srv_index_ = 0, gtao_blur_srv_index_ = 0;
    uint32_t bloom_m0_srv_index_ = 0, bloom_m1_srv_index_ = 0, bloom_m2_srv_index_ = 0, taa_hist_srv_index_[2] = {};
    uint32_t hiz_mip_srv_[5] = {}, hiz_mip_uav_[5] = {};
    uint32_t froxel_scatter_srv_index_ = 0, froxel_scatter_uav_index_ = 0, froxel_accum_srv_index_ = 0, froxel_accum_uav_index_ = 0;
    uint32_t default_depth_srv_index_ = 0, offscreen_depth_srv_index_ = 0, point_shadow_srv_index_ = 0, probe_sh_srv_base_ = 0, probe_sh_uav_base_ = 0;
    int probe_sh_tex_dims_[3] = {0, 0, 0};
    uint64_t allocated_gpu_bytes_ = 0;

    std::vector<uint8_t> sky_vs_dxil_;
    std::vector<uint8_t> pbr_vs_dxil_;
    std::unordered_map<Uuid7, CachedDX12Mesh> mesh_cache_;
    std::unordered_map<Uuid7, CachedDX12SkinnedAsset> skinned_assets_;
    std::unordered_map<std::string, DedupMeshEntry> static_mesh_dedup_;
    std::unordered_map<std::string, DedupMeshEntry> skinned_asset_dedup_;
    std::vector<PrevOccluderBounds> prev_occluders_;
    std::vector<GpuVtFeedbackEntry> pending_rvt_feedback_;
    std::unordered_map<Uuid7, CachedDX12Texture> texture_cache_;
    std::unordered_map<Uuid7, ComPtr<ID3D12PipelineState>> custom_material_psos_;
    std::unordered_map<Uuid7, ComPtr<ID3D12PipelineState>> custom_material_mrt_psos_;
    std::unordered_map<Uuid7, CachedDX12Meshlet> meshlet_cache_;

    FVioGlobalSDF cached_sdf_;
    bool has_global_sdf_ = false;
    bool has_sparse_sdf_ = false;
    uint32_t sparse_brick_count_ = 0;
    uint32_t sparse_probe_count_ = 0;
    bool surface_cache_enabled_ = false;
    FVector surface_cache_bmin_ = FVector::ZeroVector;
    FVector surface_cache_bmax_ = FVector::ZeroVector;
    int surface_cache_dims_[3] = {0, 0, 0};
    float surface_cache_sky_occ_ = 0.85f;
    std::vector<FVioSHIrradiance> surface_cache_probes_;
    std::vector<GpuClusteredLight> clustered_lights_;
    GpuPointShadowInfo point_shadow_info_{};
    GpuPointShadowFaceMatrices point_shadow_mats_{};
    GpuMpcUniforms mpc_uniforms_{};
    GpuRvtUniforms rvt_uniforms_{};
    bool has_rvt_ = false;
    GpuCloudUniforms cloud_uniforms_{};
    GpuFluidVolumeUniforms fluid_uniforms_{};
    uint32_t fluid_dims_[3] = {0, 0, 0};
    uint32_t fluid_step_count_ = 0;
    bool has_fluid_ = false;
    float render_scale_ = 1.0f;

    bool visbuf_enabled_ = false;
    bool visbuf_tile_classify_ = true;
    bool visbuf_depth_resolve_ = true;
    bool visbuf_sm66_supported_ = false;
    bool visbuf_sm66_enabled_ = false;
    GpuVisBufStats last_visbuf_stats_{};
    GpuIndirectStats last_indirect_stats_{};
    std::vector<PassTimingEntry> last_pass_timings_;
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

    struct DX12AsyncCaptureSlot {
        bool in_use = false;
        bool armed = false;
        bool submitted = false;
        bool failed = false;
        uint64_t handle = 0u;
        uint64_t frame_id = 0u;
        uint64_t tick_id = 0u;
        int width = 0;
        int height = 0;
        UINT64 fence_val = 0u;
        UINT64 buf_bytes = 0u;
        UINT64 copy_bytes = 0u;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
        ComPtr<ID3D12Resource> staging_buf;
    };
    std::vector<DX12AsyncCaptureSlot> async_capture_slots_;
    int armed_capture_slot_idx_ = -1;

    HWND hwnd_ = nullptr;
    std::string device_name_ = "DirectX 12";
    int width_ = 1280, height_ = 720;
    bool headless_ = true, initialized_ = false;
};

std::unique_ptr<IRHIDevice> CreateDX12RHIDevice() {
    return std::make_unique<DX12RHIDevice>();
}

bool VerifyDX12CudaExternalInterop(uint32_t vertex_count, float* out_max_err) {
    if (out_max_err) *out_max_err = 999.0f;
#if !defined(OOO_ENABLE_CUDA)
    (void)vertex_count;
    return false;
#else
    if (!QueryCudaDeviceInfo().available || vertex_count == 0u) return false;

    ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return false;
    ComPtr<ID3D12Device> dev;
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0;
         factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)) != DXGI_ERROR_NOT_FOUND;
         ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        adapter->GetDesc1(&desc);
        if (desc.VendorId == 0x10DEu && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&dev)))) break;
        }
        adapter.Reset();
    }
    if (!dev) return false;

    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> cmd;
    ComPtr<ID3D12Fence> fence;
    if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))) ||
        FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
        FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd))) ||
        FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence)))) {
        return false;
    }
    cmd->Close();

    // DX12 CreateCommittedResource buffers require 64 KB alignment for CUDA external memory import
    const UINT64 raw_bytes = static_cast<UINT64>(vertex_count) * sizeof(GpuVertex);
    const UINT64 shared_bytes = (raw_bytes + 65535ull) & ~65535ull;
    auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
    auto shared_rd = MakeBufferDesc(shared_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto rb_rd = MakeBufferDesc(raw_bytes);

    ComPtr<ID3D12Resource> shared_vb, rb_buf;
    if (FAILED(dev->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_SHARED, &shared_rd,
                                            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&shared_vb))) ||
        FAILED(dev->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_rd,
                                            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb_buf)))) {
        return false;
    }

    HANDLE mem_handle = nullptr, fence_handle = nullptr;
    if (FAILED(dev->CreateSharedHandle(shared_vb.Get(), nullptr, GENERIC_ALL, nullptr, &mem_handle)) ||
        FAILED(dev->CreateSharedHandle(fence.Get(), nullptr, GENERIC_ALL, nullptr, &fence_handle))) {
        if (mem_handle) CloseHandle(mem_handle);
        if (fence_handle) CloseHandle(fence_handle);
        return false;
    }

    FVioCudaExternalMemory ext_mem{};
    FVioCudaExternalSemaphore ext_sem{};
    const bool imp_ok =
        CudaImportExternalMemory(ECudaExternalHandleType::D3D12Resource,
                                 static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mem_handle)),
                                 shared_bytes, ext_mem) &&
        CudaImportExternalSemaphore(ECudaExternalHandleType::Win32NT,
                                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fence_handle)),
                                    ext_sem);
    CloseHandle(mem_handle);
    CloseHandle(fence_handle);
    if (!imp_ok) {
        CudaReleaseExternalMemory(ext_mem);
        CudaReleaseExternalSemaphore(ext_sem);
        return false;
    }

    // Build test skin vertices + bone transform
    std::vector<GpuSkinVertex> in_verts(vertex_count);
    for (uint32_t i = 0; i < vertex_count; ++i) {
        in_verts[i].pos[0] = static_cast<float>(i) * 0.5f;
        in_verts[i].pos[1] = static_cast<float>(i % 7) * 1.25f;
        in_verts[i].pos[2] = 2.0f;
        in_verts[i].source_vertex_id = i;
        in_verts[i].normal[0] = 0; in_verts[i].normal[1] = 0; in_verts[i].normal[2] = 32767;
        in_verts[i].bone_indices[0] = 0;
        in_verts[i].bone_weights[0] = 255;
    }
    GpuMat4 bone{};
    bone.m[0] = 1.f; bone.m[5] = 1.f; bone.m[10] = 1.f; bone.m[15] = 1.f;
    bone.m[12] = 10.f; bone.m[13] = -4.f; bone.m[14] = 7.5f;

    std::vector<GpuVertex> ref_out(vertex_count);
    CpuReferenceSkinAndMorph(in_verts.data(), vertex_count, &bone, 1u, nullptr, 0u, ref_out.data());

    // Signal 1 from DX12 -> CUDA waits on 1, skins directly into shared D3D12 buffer, signals 2 -> DX12 waits on 2 & reads back
    queue->Signal(fence.Get(), 1u);
    ext_sem.timeline_value = 1u;
    const bool disp_ok = CudaDispatchInteropSkinAndSignal(
        in_verts.data(), vertex_count, &bone, 1u, nullptr, 0u,
        ext_mem, ext_sem, 1u, 2u);
    if (!disp_ok) {
        CudaReleaseExternalMemory(ext_mem);
        CudaReleaseExternalSemaphore(ext_sem);
        return false;
    }

    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (fence->GetCompletedValue() < 2u && ev) {
        fence->SetEventOnCompletion(2u, ev);
        WaitForSingleObject(ev, 5000);
    }
    if (ev) CloseHandle(ev);

    alloc->Reset();
    cmd->Reset(alloc.Get(), nullptr);
    auto toSrc = MakeTransition(shared_vb.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->ResourceBarrier(1, &toSrc);
    cmd->CopyBufferRegion(rb_buf.Get(), 0, shared_vb.Get(), 0, raw_bytes);
    cmd->Close();
    ID3D12CommandList* lists[] = {cmd.Get()};
    queue->ExecuteCommandLists(1, lists);
    queue->Signal(fence.Get(), 3u);
    HANDLE ev2 = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (fence->GetCompletedValue() < 3u && ev2) {
        fence->SetEventOnCompletion(3u, ev2);
        WaitForSingleObject(ev2, 5000);
    }
    if (ev2) CloseHandle(ev2);

    float max_err = 0.0f;
    GpuVertex* mapped = nullptr;
    if (SUCCEEDED(rb_buf->Map(0, nullptr, reinterpret_cast<void**>(&mapped))) && mapped) {
        for (uint32_t i = 0; i < vertex_count; ++i) {
            for (int k = 0; k < 3; ++k) {
                max_err = std::max(max_err, std::fabs(mapped[i].pos[k] - ref_out[i].pos[k]));
            }
        }
        rb_buf->Unmap(0, nullptr);
    } else {
        max_err = 999.0f;
    }

    CudaReleaseExternalMemory(ext_mem);
    CudaReleaseExternalSemaphore(ext_sem);
    if (out_max_err) *out_max_err = max_err;
    return max_err < 1e-4f;
#endif
}

} // namespace ooo
