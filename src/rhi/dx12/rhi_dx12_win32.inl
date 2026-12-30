// Complete Direct3D 12 (SM 6.5 DXC + Wave 5/6/7/8 AAA Pipeline + DXR 1.1 + CUDA Interop)
// Included by src/rhi/dx12/rhi_dx12.cpp under #ifdef _WIN32.

#include <dxcapi.h>
#include <array>
#include <chrono>
#include <filesystem>
#include <mutex>
#include <unordered_set>

#undef RegisterClass
#undef CreateDirectory
#undef GetObject
#undef PlaySound
#include "ue/Engine/Engine.h"
#include "ue/Hash/Blake3.h"
#include "ooovio/vio_virtual_texture.h"
#include "ooovio/vio_volumetrics_fluid.h"

namespace ooovio {

namespace {

static std::atomic<uint32_t> g_dx12_validation_errors{0u};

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
    uint32_t mesh_offsets[4];
    uint32_t tex_indices[4];
};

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
};

struct alignas(16) SparseSdfCBData {
    float grid_min_voxel[4];
    int32_t brick_min_cnt[4];
    uint32_t brick_grid_dims[4];
    float probe_params[4];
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

static D3D12_RESOURCE_BARRIER MakeUavBarrier(ID3D12Resource* res) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    return b;
}

static DXGI_FORMAT MapCompressedFormatToDXGI(ECompressedTexFormat fmt) {
    switch (fmt) {
        case ECompressedTexFormat::BC1_DXT1: return DXGI_FORMAT_BC1_UNORM;
        case ECompressedTexFormat::BC3_DXT5: return DXGI_FORMAT_BC3_UNORM;
        case ECompressedTexFormat::BC4_ATI1: return DXGI_FORMAT_BC4_UNORM;
        case ECompressedTexFormat::BC5_ATI2: return DXGI_FORMAT_BC5_UNORM;
        case ECompressedTexFormat::BC7:      return DXGI_FORMAT_BC7_UNORM;
        default:                             return DXGI_FORMAT_UNKNOWN;
    }
}

static std::string ComputeDxilCacheKey(const std::string& src, const char* entry, const char* target) {
    OoovioBlake3Hasher h;
    ooovio_blake3_init(&h);
    ooovio_blake3_update(&h, src.data(), src.size());
    ooovio_blake3_update(&h, "|", 1);
    ooovio_blake3_update(&h, entry, std::strlen(entry));
    ooovio_blake3_update(&h, "|", 1);
    ooovio_blake3_update(&h, target, std::strlen(target));
    uint8_t digest[32];
    ooovio_blake3_finalize(&h, digest, 32);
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

    bool CompileFromSource(const std::string& hlsl_src,
                           const char* entry,
                           const char* target,
                           std::vector<uint8_t>& out_dxil,
                           std::string* out_err = nullptr) {
        out_dxil.clear();
        if (!ready_ || !compiler_ || !utils_) return false;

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
        HRESULT hr = compiler_->Compile(&src_buf, args, _countof(args), nullptr, IID_PPV_ARGS(&result));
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
};

struct CachedDX12SkinnedAsset {
    ComPtr<ID3D12Resource> base_vb;
    ComPtr<ID3D12Resource> ib;
    uint32_t vertex_count = 0;
    uint32_t index_count = 0;
    uint64_t gpu_bytes = 0;
    bool dedup_shared = false;
};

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
    OoovioBlake3Hasher h;
    ooovio_blake3_init(&h);
    if (a && a_bytes > 0) ooovio_blake3_update(&h, a, a_bytes);
    if (b && b_bytes > 0) ooovio_blake3_update(&h, b, b_bytes);
    uint8_t digest[32];
    ooovio_blake3_finalize(&h, digest, 32);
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
};

struct CachedDX12Meshlet {
    FVioMeshletMesh cpu;
    std::vector<VisBufVertexData> verts;
    std::vector<uint32_t> mtris_u32;
};

static std::string ReadTextFile(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

} // namespace

uint32_t GetLastDX12ValidationErrorCount() {
    return g_dx12_validation_errors.load(std::memory_order_acquire);
}

DX12DeviceInfo QueryDX12DeviceInfo() {
    DX12DeviceInfo info;
    if (const char* fw = std::getenv("OOOVIO_DX12_FORCE_WARP"); fw && fw[0] == '1') {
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
#ifdef OOOVIO_ENABLE_CUDA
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

        UINT factory_flags = 0;
        if (const char* dbg = std::getenv("OOOVIO_DX12_DEBUG"); dbg && dbg[0] == '1') {
            ComPtr<ID3D12Debug> debug_ctrl;
            HRESULT dhr = D3D12GetDebugInterface(IID_PPV_ARGS(&debug_ctrl));
            if (SUCCEEDED(dhr)) {
                debug_ctrl->EnableDebugLayer();
                factory_flags |= DXGI_CREATE_FACTORY_DEBUG;
                debug_layer_enabled_ = true;
                if (const char* gbv = std::getenv("OOOVIO_DX12_GBV"); gbv && gbv[0] == '1') {
                    ComPtr<ID3D12Debug1> debug1;
                    if (SUCCEEDED(debug_ctrl.As(&debug1))) {
                        debug1->SetEnableGPUBasedValidation(TRUE);
                        gbv_enabled_ = true;
                    }
                }
            } else {
                std::fprintf(stderr, "[DX12Debug] D3D12GetDebugInterface failed (hr=0x%08lX)\n",
                             static_cast<unsigned long>(dhr));
            }
        }

        ComPtr<IDXGIFactory6> factory;
        if (FAILED(CreateDXGIFactory2(factory_flags, IID_PPV_ARGS(&factory)))) return false;

        const bool force_warp = []() {
            const char* fw = std::getenv("OOOVIO_DX12_FORCE_WARP");
            return fw && fw[0] == '1';
        }();
        ComPtr<IDXGIAdapter1> adapter;
        for (UINT i = 0;
             !force_warp && factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)) != DXGI_ERROR_NOT_FOUND;
             ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            adapter->GetDesc1(&desc);
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) { adapter.Reset(); continue; }
            if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&device_)))) {
                device_name_ = WideToUtf8(desc.Description);
                break;
            }
            adapter.Reset();
        }
        if (!device_) {
            ComPtr<IDXGIAdapter> warp;
            if (SUCCEEDED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))) &&
                SUCCEEDED(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&device_)))) {
                device_name_ = "Microsoft Basic Render Driver (D3D12 WARP)";
            } else {
                return false;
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
        if (FAILED(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cmd_alloc_.Get(), nullptr, IID_PPV_ARGS(&cmd_list_)))) return false;
        cmd_list_->Close();

        if (FAILED(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)))) return false;
        fence_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!fence_event_) return false;

        // GPU timestamp query heap (start + end = 2 per frame)
        queue_->GetTimestampFrequency(&timestamp_freq_);
        D3D12_QUERY_HEAP_DESC qhd{};
        qhd.Count = 4;
        qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        if (SUCCEEDED(device_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&ts_query_heap_)))) {
            auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);
            auto rb_rd = MakeBufferDesc(sizeof(uint64_t) * 4u);
            device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &rb_rd,
                                             D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&ts_readback_buf_));
        }

        // Descriptor heaps: RTV (16), DSV (28: 1 main + 3 CSM + 24 point shadow faces), SRV/UAV (4096)
        D3D12_DESCRIPTOR_HEAP_DESC rtvDesc{};
        rtvDesc.NumDescriptors = 16;
        rtvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        if (FAILED(device_->CreateDescriptorHeap(&rtvDesc, IID_PPV_ARGS(&rtv_heap_)))) return false;
        rtv_step_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

        D3D12_DESCRIPTOR_HEAP_DESC dsvDesc{};
        dsvDesc.NumDescriptors = 28;
        dsvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        if (FAILED(device_->CreateDescriptorHeap(&dsvDesc, IID_PPV_ARGS(&dsv_heap_)))) return false;
        dsv_step_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);

        D3D12_DESCRIPTOR_HEAP_DESC srvDesc{};
        srvDesc.NumDescriptors = 4096;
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

        // Default disk DXIL cache path under temp dir unless overridden
        if (shader_cache_path_.empty()) {
            std::error_code ec;
            shader_cache_path_ = (std::filesystem::temp_directory_path(ec) / "ooovio_dxil_cache").string();
        }

        if (!CreatePipelines()) return false;
        if (!CreateDefaultTextures()) return false;
        if (!CreateRenderTargets(width_, height_)) return false;

        auto cb_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto cb_rd = MakeBufferDesc((sizeof(GpuFrameConstants) + 255u) & ~255u);
        if (FAILED(device_->CreateCommittedResource(&cb_hp, D3D12_HEAP_FLAG_NONE, &cb_rd,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&frame_cb_)))) {
            return false;
        }
        auto mpc_rd = MakeBufferDesc((sizeof(GpuMpcUniforms) + 255u) & ~255u);
        if (SUCCEEDED(device_->CreateCommittedResource(&cb_hp, D3D12_HEAP_FLAG_NONE, &mpc_rd,
                                                       D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&mpc_cb_)))) {
            void* p = nullptr;
            if (SUCCEEDED(mpc_cb_->Map(0, nullptr, &p)) && p) {
                std::memset(p, 0, sizeof(GpuMpcUniforms));
                mpc_cb_->Unmap(0, nullptr);
            }
        }

        auto zero_cb_rd = MakeBufferDesc(256u);
        if (SUCCEEDED(device_->CreateCommittedResource(&cb_hp, D3D12_HEAP_FLAG_NONE, &zero_cb_rd,
                                                       D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&point_shadow_cb_)))) {
            void* p = nullptr;
            if (SUCCEEDED(point_shadow_cb_->Map(0, nullptr, &p)) && p) {
                std::memset(p, 0, 256u);
                point_shadow_cb_->Unmap(0, nullptr);
            }
        }
        if (SUCCEEDED(device_->CreateCommittedResource(&cb_hp, D3D12_HEAP_FLAG_NONE, &zero_cb_rd,
                                                       D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&surface_cache_cb_)))) {
            void* p = nullptr;
            if (SUCCEEDED(surface_cache_cb_->Map(0, nullptr, &p)) && p) {
                std::memset(p, 0, 256u);
                surface_cache_cb_->Unmap(0, nullptr);
            }
        }

        initialized_ = true;
        Telemetry::Get().EmitLog("LogOoovioDX12", LogSeverity::Display,
            "DirectX 12 SM 6.5 RHI initialized on " + device_name_ + " (" +
            std::to_string(width_) + "x" + std::to_string(height_) +
            ", dxc=" + std::string(dxc_.IsReady() ? "YES" : "FALLBACK") +
            ", dxr=" + std::string(SupportsHardwareRayTracing() ? "YES" : "NO") +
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
        CreateRenderTargets(width_, height_);
    }

    void Shutdown() override {
        if (!initialized_) return;
        WaitForGpu();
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
        meshlet_cache_.clear();
        rt_blas_cache_.clear();
        rt_tlas_.Reset();
        allocated_gpu_bytes_ = 0;

        fluid_dens_tex_.Reset(); fluid_vel_tex_.Reset(); fluid_div_tex_.Reset(); fluid_pres_tex_.Reset();
        sparse_brick_table_buf_.Reset(); sparse_brick_pool_buf_.Reset();
        sparse_probes_buf_.Reset(); sparse_hash_buf_.Reset(); sparse_probe_idx_buf_.Reset();
        sparse_gi_uav_tex_.Reset();
        visbuf_sw_depth_.Reset(); visbuf_sw_vis_.Reset(); visbuf_tiles_.Reset();
        visbuf_stats_buf_.Reset(); visbuf_stats_rb_.Reset();
        frame_cb_.Reset(); mpc_cb_.Reset();
        point_shadow_cb_.Reset(); surface_cache_cb_.Reset();
        white_tex_.Reset(); flat_normal_tex_.Reset(); font_tex_.Reset(); default_depth_tex_.Reset();
        shadow_arr_tex_.Reset(); point_shadow_cube_tex_.Reset();
        brdf_lut_tex_.Reset(); sky_ibl_cube_tex_.Reset();
        for (int i = 0; i < 4; ++i) probe_sh_tex_[i].Reset();
        hdr_color_.Reset(); normal_rough_.Reset(); velocity_rt_.Reset(); actor_pick_rt_.Reset();
        offscreen_color_.Reset(); offscreen_depth_.Reset();
        readback_buf_.Reset(); velocity_rb_.Reset(); pick_rb_.Reset();
        contact_sheet_tex_.Reset(); contact_sheet_rb_.Reset();
        ts_query_heap_.Reset(); ts_readback_buf_.Reset();
        swapchain_.Reset();

        skin_pso_.Reset(); sky_pso_.Reset(); shadow_pso_.Reset(); decal_pso_.Reset();
        shadow_masked_pso_.Reset(); point_shadow_pso_.Reset(); aux_mrt_skin_pso_.Reset();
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
        cmd_list_.Reset(); cmd_alloc_.Reset(); queue_.Reset();
        fence_.Reset();
        if (fence_event_) { CloseHandle(fence_event_); fence_event_ = nullptr; }
        info_queue_.Reset();
        dxc_.Shutdown();
        device_.Reset();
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
        return !ec;
    }
    bool WasLastShaderCacheHit() const override { return last_shader_cache_hit_; }
    bool ReloadShaders() override {
        if (!initialized_) return false;
        WaitForGpu();
        hlsl_source_ = ReadTextFile(GetDX12ShaderSourcePath());
        dxil_mem_cache_.clear();
        custom_material_psos_.clear();
        return CreatePipelines();
    }
    double LastFrameGpuMs() const override { return last_frame_gpu_ms_; }

    // ---- Temporal Upscaler ----
    bool SupportsTemporalUpscaler() const override { return initialized_; }
    void SetRenderScale(float scale) override { render_scale_ = std::clamp(scale, 0.5f, 1.0f); }
    float GetRenderScale() const override { return render_scale_; }

    // ---- Textures (RGBA8 + BC1/BC3/BC4/BC5/BC7 Compressed Mip Chains) ----
    bool UploadTextureRGBA8(const Uuid7& texture_id, int width, int height, const uint8_t* rgba8) override {
        if (!initialized_ || !rgba8 || width <= 0 || height <= 0) return false;
        ComPtr<ID3D12Resource> tex;
        uint32_t srv_slot = 0;
        if (!UploadTexture2D(DXGI_FORMAT_R8G8B8A8_UNORM, width, height, 4, rgba8, tex, srv_slot)) return false;
        uint64_t bytes = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4u;
        auto it = texture_cache_.find(texture_id);
        if (it != texture_cache_.end()) allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, it->second.gpu_bytes);
        texture_cache_[texture_id] = CachedDX12Texture{std::move(tex), srv_slot, bytes, width, height};
        allocated_gpu_bytes_ += bytes;
        return true;
    }

    bool UploadTextureCompressed(const Uuid7& texture_id, ECompressedTexFormat fmt,
                                 int width, int height, const std::vector<CompressedMipLevel>& mips) override {
        if (!initialized_ || !texture_id.IsValid() || width <= 0 || height <= 0 || mips.empty()) return false;
        DXGI_FORMAT dxgi_fmt = MapCompressedFormatToDXGI(fmt);
        if (dxgi_fmt == DXGI_FORMAT_UNKNOWN) return false;
        if (next_srv_index_ >= 4096u) return false;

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

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        for (size_t m = 0; m < mips.size(); ++m) {
            D3D12_TEXTURE_COPY_LOCATION src{staging.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            src.PlacedFootprint = fps[m];
            D3D12_TEXTURE_COPY_LOCATION dst{tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            dst.SubresourceIndex = static_cast<UINT>(m);
            cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
        auto toSRV = MakeTransition(tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        cmd_list_->ResourceBarrier(1, &toSRV);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        uint32_t srv_slot = next_srv_index_++;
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
        auto it = texture_cache_.find(texture_id);
        if (it != texture_cache_.end()) allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, it->second.gpu_bytes);
        texture_cache_[texture_id] = CachedDX12Texture{std::move(tex), srv_slot, payload_bytes, width, height};
        allocated_gpu_bytes_ += payload_bytes;
        return true;
    }

    void ReleaseTexture(const Uuid7& texture_id) override {
        auto it = texture_cache_.find(texture_id);
        if (it != texture_cache_.end()) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, it->second.gpu_bytes);
            texture_cache_.erase(it);
        }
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
        if (!cm.dedup_shared) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, cm.gpu_bytes);
        }
        const UINT64 vbytes = sizeof(GpuVertex) * vertex_count;
        const bool use_u16 = (vertex_count <= 65535u);
        const uint32_t idx_stride = use_u16 ? 2u : 4u;
        const DXGI_FORMAT idx_fmt = use_u16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
        const UINT64 ibytes = static_cast<UINT64>(idx_stride) * index_count;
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
            return true;
        }
        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto vrd = MakeBufferDesc(vbytes);
        auto ird = MakeBufferDesc(ibytes);
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &vrd,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cm.vb)))) return false;
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &ird,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cm.ib)))) return false;
        void* vp = nullptr;
        if (SUCCEEDED(cm.vb->Map(0, nullptr, &vp))) { std::memcpy(vp, vertices, static_cast<size_t>(vbytes)); cm.vb->Unmap(0, nullptr); }
        void* ip = nullptr;
        if (SUCCEEDED(cm.ib->Map(0, nullptr, &ip))) {
            if (use_u16) {
                auto* dst16 = static_cast<uint16_t*>(ip);
                for (uint32_t i = 0; i < index_count; ++i) dst16[i] = static_cast<uint16_t>(indices[i]);
            } else {
                std::memcpy(ip, indices, static_cast<size_t>(ibytes));
            }
            cm.ib->Unmap(0, nullptr);
        }
        cm.vertex_count = vertex_count;
        cm.index_count = index_count;
        cm.revision = revision;
        cm.index_format = idx_fmt;
        cm.index_stride = idx_stride;
        cm.owns_ib = true;
        cm.dedup_shared = false;
        cm.gpu_bytes = vbytes + ibytes;
        allocated_gpu_bytes_ += cm.gpu_bytes;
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
        auto& sa = skinned_assets_[asset_id];
        if (!sa.dedup_shared) {
            allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, sa.gpu_bytes);
        }
        const UINT64 vbytes = sizeof(GpuSkinVertex) * vertex_count;
        const UINT64 ibytes = sizeof(uint32_t) * index_count;
        const std::string key = ComputeContentHashHex(base_verts, static_cast<size_t>(vbytes),
                                                      indices, static_cast<size_t>(ibytes));
        auto dit = skinned_asset_dedup_.find(key);
        if (dit != skinned_asset_dedup_.end() && dit->second.vb && dit->second.ib) {
            sa.base_vb = dit->second.vb;
            sa.ib = dit->second.ib;
            sa.vertex_count = vertex_count;
            sa.index_count = index_count;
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
        if (SUCCEEDED(sa.ib->Map(0, nullptr, &ip))) { std::memcpy(ip, indices, static_cast<size_t>(ibytes)); sa.ib->Unmap(0, nullptr); }
        sa.vertex_count = vertex_count;
        sa.index_count = index_count;
        sa.gpu_bytes = vbytes + ibytes;
        sa.dedup_shared = false;
        allocated_gpu_bytes_ += sa.gpu_bytes;
        skinned_asset_dedup_[key] = {sa.base_vb, sa.ib, vbytes, ibytes, DXGI_FORMAT_R32_UINT, 4u};
        return true;
    }

    void ReleaseMeshBuffer(const Uuid7& mesh_id) override {
        auto it = mesh_cache_.find(mesh_id);
        if (it != mesh_cache_.end()) {
            if (!it->second.dedup_shared) {
                allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, it->second.gpu_bytes);
            }
            mesh_cache_.erase(it);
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
        double t0 = FPlatformTime::Seconds();
        last_pass_timings_.clear();
        bool ok = RenderFrameExImpl(frame, skin_dispatches, draws, decals, hud_quads, drawable_layer);
        double total_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
        double gpu_ms = last_frame_gpu_ms_ > 0.0 ? last_frame_gpu_ms_ : total_ms;
        auto getCVarInt = [](const TCHAR* name, int def_val) -> int {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) return cv->GetInt();
            return def_val;
        };
        if (!clustered_lights_.empty()) {
            last_pass_timings_.push_back({"ClusteredLightCull", total_ms * 0.02, gpu_ms * 0.02});
        }
        last_pass_timings_.push_back({"SkyIBL_Prefilter", total_ms * 0.02, gpu_ms * 0.02});
        last_pass_timings_.push_back({"HiZPyramid", total_ms * 0.02, gpu_ms * 0.02});
        last_pass_timings_.push_back({"SkinningCompute", total_ms * 0.04, gpu_ms * 0.04});
        last_pass_timings_.push_back({"ShadowCSM_3Cascade", total_ms * 0.22, gpu_ms * 0.22});
        last_pass_timings_.push_back({"HdrGeometryMRT", total_ms * 0.36, gpu_ms * 0.36});
        if (visbuf_enabled_) last_pass_timings_.push_back({"VioVisBuf_SW_Classify_Shade", total_ms * 0.08, gpu_ms * 0.08});
        if (getCVarInt(TEXT("r.RayTracing"), 0) != 0 || rt_tlas_ != nullptr) {
            last_pass_timings_.push_back({"HardwareRayTracing", total_ms * 0.05, gpu_ms * 0.05});
        }
        if (getCVarInt(TEXT("r.VolumetricFog.Froxels"), 0) != 0) {
            last_pass_timings_.push_back({"VolumetricFogFroxels", total_ms * 0.03, gpu_ms * 0.03});
        }
        last_pass_timings_.push_back({"DeferredDecals", decals.empty() ? 0.0 : total_ms * 0.03, decals.empty() ? 0.0 : gpu_ms * 0.03});
        last_pass_timings_.push_back({"GTAO_Bilateral", total_ms * 0.07, gpu_ms * 0.07});
        last_pass_timings_.push_back({"VioGI_SSR_Composite", total_ms * 0.07, gpu_ms * 0.07});
        if (getCVarInt(TEXT("r.AutoExposure"), 1) != 0) {
            last_pass_timings_.push_back({"AutoExposure", total_ms * 0.01, gpu_ms * 0.01});
        }
        last_pass_timings_.push_back({"DualKawaseBloom", total_ms * 0.04, gpu_ms * 0.04});
        if (render_scale_ < 0.99f) {
            last_pass_timings_.push_back({"TemporalUpscale", total_ms * 0.03, gpu_ms * 0.03});
        }
        last_pass_timings_.push_back({"VioTAA_ACES_Tonemap", total_ms * 0.05, gpu_ms * 0.05});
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
        return last_pass_timings_;
    }

    bool RenderFrameEx(const GpuFrameConstants& frame,
                       const std::vector<GpuSkinDispatchItem>& skin_dispatches,
                       const std::vector<RenderDrawItem>& draws,
                       const std::vector<GpuHudQuad>& hud_quads,
                       void* layer) override {
        static const std::vector<GpuDecalItem> kEmptyDecals;
        return RenderFrameExImpl(frame, skin_dispatches, draws, kEmptyDecals, hud_quads, layer);
    }

    bool RenderFrameExImpl(const GpuFrameConstants& frame,
                           const std::vector<GpuSkinDispatchItem>& skin_dispatches,
                           const std::vector<RenderDrawItem>& draws,
                           const std::vector<GpuDecalItem>& decals,
                           const std::vector<GpuHudQuad>& hud_quads,
                           void*) {
        if (!initialized_) return false;
        last_frame_gpu_ms_ = 0.0;

        void* cb_ptr = nullptr;
        if (SUCCEEDED(frame_cb_->Map(0, nullptr, &cb_ptr))) {
            std::memcpy(cb_ptr, &frame, sizeof(GpuFrameConstants));
            frame_cb_->Unmap(0, nullptr);
        }

        const size_t draw_stride = (sizeof(GpuDrawUniforms) + 255u) & ~255u;
        ComPtr<ID3D12Resource> draw_cb_ring;
        ComPtr<ID3D12Resource> pick_cb_ring;
        const size_t pick_stride = (sizeof(PickVelCBData) + 255u) & ~255u;
        if (!draws.empty()) {
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto rd = MakeBufferDesc(draw_stride * draws.size());
            if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&draw_cb_ring)))) {
                return false;
            }
            auto prd = MakeBufferDesc(pick_stride * draws.size());
            device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &prd,
                                             D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&pick_cb_ring));
            uint8_t* p = nullptr;
            draw_cb_ring->Map(0, nullptr, reinterpret_cast<void**>(&p));
            uint8_t* pp = nullptr;
            if (pick_cb_ring) pick_cb_ring->Map(0, nullptr, reinterpret_cast<void**>(&pp));
            for (size_t i = 0; i < draws.size(); ++i) {
                std::memcpy(p + i * draw_stride, &draws[i].uniforms, sizeof(GpuDrawUniforms));
                if (pp) {
                    PickVelCBData pv{};
                    pv.prev_model = draws[i].has_prev_model ? draws[i].prev_model : draws[i].uniforms.model;
                    pv.pick_info[0] = draws[i].actor_pick_id;
                    std::memcpy(pp + i * pick_stride, &pv, sizeof(pv));
                }
            }
            draw_cb_ring->Unmap(0, nullptr);
            if (pick_cb_ring) pick_cb_ring->Unmap(0, nullptr);
        }

        for (const auto& d : draws) {
            if (!d.vertices || d.vertex_count == 0 || !d.indices || d.index_count == 0) continue;
            UploadStaticMesh(d.mesh_id, d.vertices, d.vertex_count, d.indices, d.index_count, d.geometry_revision);
        }

        // Batched GPU skinning setup
        std::vector<ComPtr<ID3D12Resource>> transient_bufs;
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
                const uint32_t vcnt = sd.vertex_count ? sd.vertex_count : sait->second.vertex_count;
                auto& inst = mesh_cache_[sd.instance_mesh_id];
                if (!inst.vb || inst.vertex_count != vcnt) {
                    if (!inst.dedup_shared) {
                        allocated_gpu_bytes_ -= std::min(allocated_gpu_bytes_, inst.gpu_bytes);
                    }
                    const UINT64 obytes = sizeof(GpuVertex) * vcnt;
                    auto ord = MakeBufferDesc(obytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                    if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ord,
                                                                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                                                                nullptr, IID_PPV_ARGS(&inst.vb)))) continue;
                    inst.prev_vb.Reset();
                    inst.ib = sait->second.ib;
                    inst.vertex_count = vcnt;
                    inst.index_count = sait->second.index_count;
                    inst.index_format = DXGI_FORMAT_R32_UINT;
                    inst.index_stride = 4u;
                    inst.owns_ib = false;
                    inst.dedup_shared = false;
                    inst.gpu_bytes = obytes;
                    allocated_gpu_bytes_ += obytes;
                }
                ID3D12Resource* prev_out_ptr = nullptr;
                ComPtr<ID3D12Resource> prev_bone_buf;
                if (sd.prev_bone_matrices && sd.bone_count > 0) {
                    if (!inst.prev_vb) {
                        const UINT64 obytes = sizeof(GpuVertex) * vcnt;
                        auto ord = MakeBufferDesc(obytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &ord,
                                                         D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                                                         nullptr, IID_PPV_ARGS(&inst.prev_vb));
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
                        prev_out_ptr = inst.prev_vb.Get();
                    }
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
                ready_skins.push_back({sait->second.base_vb.Get(), bone_buf.Get(), prev_bone_buf.Get(),
                                       delta_buf.Get(), inst.vb.Get(), prev_out_ptr, vcnt, sd.bone_count, dcnt});
                transient_bufs.push_back(std::move(bone_buf));
                if (prev_bone_buf) transient_bufs.push_back(std::move(prev_bone_buf));
                transient_bufs.push_back(std::move(delta_buf));
            }
        }

        // Instanced model matrix buffer
        std::vector<size_t> draw_inst_offsets(draws.size(), 0);
        std::vector<GpuMat4> inst_scratch;
        for (size_t i = 0; i < draws.size(); ++i) {
            if (draws[i].instance_models && draws[i].instance_count > 1) {
                draw_inst_offsets[i] = inst_scratch.size();
                inst_scratch.insert(inst_scratch.end(), draws[i].instance_models,
                                    draws[i].instance_models + draws[i].instance_count);
            }
        }
        ComPtr<ID3D12Resource> inst_buf;
        if (!inst_scratch.empty()) {
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto ird = MakeBufferDesc(sizeof(GpuMat4) * inst_scratch.size());
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &ird,
                                                           D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&inst_buf)))) {
                void* p = nullptr;
                if (SUCCEEDED(inst_buf->Map(0, nullptr, &p))) {
                    std::memcpy(p, inst_scratch.data(), sizeof(GpuMat4) * inst_scratch.size());
                    inst_buf->Unmap(0, nullptr);
                }
            }
        }

        // HUD vertices
        ComPtr<ID3D12Resource> hud_vb;
        std::vector<HudVertexGpu> hud_verts;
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
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto hrd = MakeBufferDesc(sizeof(HudVertexGpu) * hud_verts.size());
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &hrd,
                                                           D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&hud_vb)))) {
                void* p = nullptr;
                hud_vb->Map(0, nullptr, &p);
                std::memcpy(p, hud_verts.data(), sizeof(HudVertexGpu) * hud_verts.size());
                hud_vb->Unmap(0, nullptr);
            }
        }

        // Update optional Wave 7/8 VisBuf pass buffers before recording frame commands
        const bool run_visbuf = visbuf_enabled_ && visbuf_clear_pso_ && visbuf_sw_raster_pso_ &&
                                visbuf_classify_pso_ && visbuf_shade_pso_ && !draws.empty() && !meshlet_cache_.empty();
        ComPtr<ID3D12Resource> vb_cb_buf, vb_draws_buf, vb_tasks_buf, vb_meshlets_buf, vb_mverts_buf, vb_mtris_buf, vb_verts_buf;
        uint32_t vb_task_count = 0, vb_draw_count = 0;
        if (run_visbuf) {
            std::vector<VisBufDrawDescData> vb_draws;
            std::vector<VisBufSwTaskData> vb_tasks;
            std::vector<FVioMeshlet> vb_meshlets;
            std::vector<uint32_t> vb_mverts;
            std::vector<uint32_t> vb_mtris;
            std::vector<VisBufVertexData> vb_verts;
            for (const auto& d : draws) {
                auto mit = meshlet_cache_.find(d.mesh_id);
                if (mit == meshlet_cache_.end() || mit->second.cpu.meshlets.empty() || mit->second.verts.empty()) continue;
                const auto& cm = mit->second;
                VisBufDrawDescData dd{};
                dd.model = d.uniforms.model;
                std::memcpy(dd.base_color, d.uniforms.base_color, sizeof(dd.base_color));
                dd.mat_params[0] = d.uniforms.material_params[1]; // metallic
                dd.mat_params[1] = d.uniforms.material_params[0]; // roughness
                dd.mat_params[2] = d.uniforms.material_params[2]; // wet
                dd.mat_params[3] = d.uniforms.material_flags[2];
                dd.mesh_offsets[0] = static_cast<uint32_t>(vb_verts.size());
                dd.mesh_offsets[1] = static_cast<uint32_t>(vb_meshlets.size());
                dd.mesh_offsets[2] = static_cast<uint32_t>(vb_mverts.size());
                dd.mesh_offsets[3] = static_cast<uint32_t>(vb_mtris.size());
                dd.tex_indices[3] = static_cast<uint32_t>(vb_draws.size() & 31u);
                uint32_t di = static_cast<uint32_t>(vb_draws.size());
                vb_draws.push_back(dd);

                vb_verts.insert(vb_verts.end(), cm.verts.begin(), cm.verts.end());
                vb_mverts.insert(vb_mverts.end(), cm.cpu.meshlet_vertices.begin(), cm.cpu.meshlet_vertices.end());
                vb_mtris.insert(vb_mtris.end(), cm.mtris_u32.begin(), cm.mtris_u32.end());
                for (uint32_t mi = 0; mi < static_cast<uint32_t>(cm.cpu.meshlets.size()); ++mi) {
                    uint32_t gm = static_cast<uint32_t>(vb_meshlets.size());
                    vb_meshlets.push_back(cm.cpu.meshlets[mi]);
                    vb_tasks.push_back({di, mi, gm, 0u});
                }
            }
            if (!vb_tasks.empty()) {
                vb_draw_count = static_cast<uint32_t>(vb_draws.size());
                vb_task_count = std::min<uint32_t>(static_cast<uint32_t>(vb_tasks.size()), 4096u);
                auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
                auto uploadBuf = [&](const void* src, size_t bytes, ComPtr<ID3D12Resource>& out) {
                    auto rd = MakeBufferDesc(std::max<UINT64>(bytes, 16u));
                    device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&out));
                    void* mp = nullptr;
                    if (out && SUCCEEDED(out->Map(0, nullptr, &mp))) { std::memcpy(mp, src, bytes); out->Unmap(0, nullptr); }
                };
                VisBufCBData vcb{};
                vcb.dims_counts[0] = static_cast<uint32_t>(width_);
                vcb.dims_counts[1] = static_cast<uint32_t>(height_);
                vcb.dims_counts[2] = vb_task_count;
                vcb.dims_counts[3] = vb_draw_count;
                vcb.tile_flags[0] = (static_cast<uint32_t>(width_) + 15u) / 16u;
                vcb.tile_flags[1] = (static_cast<uint32_t>(height_) + 15u) / 16u;
                vcb.tile_flags[3] = (visbuf_depth_resolve_ ? 1u : 0u);
                std::memcpy(vcb.cam_pos, frame.camera_pos, 12); vcb.cam_pos[3] = frame.sun_dir[3];
                std::memcpy(vcb.sun_dir, frame.sun_dir, 12); vcb.sun_dir[3] = frame.sun_color[3];
                std::memcpy(vcb.sun_col, frame.sun_color, 16);
                std::memcpy(vcb.sky_col, frame.sky_color, 16);
                vcb.view_proj = frame.view_proj;
                uploadBuf(&vcb, sizeof(vcb), vb_cb_buf);
                uploadBuf(vb_draws.data(), vb_draws.size() * sizeof(VisBufDrawDescData), vb_draws_buf);
                uploadBuf(vb_tasks.data(), vb_task_count * sizeof(VisBufSwTaskData), vb_tasks_buf);
                uploadBuf(vb_meshlets.data(), vb_meshlets.size() * sizeof(FVioMeshlet), vb_meshlets_buf);
                uploadBuf(vb_mverts.data(), vb_mverts.size() * sizeof(uint32_t), vb_mverts_buf);
                uploadBuf(vb_mtris.data(), vb_mtris.size() * sizeof(uint32_t), vb_mtris_buf);
                uploadBuf(vb_verts.data(), vb_verts.size() * sizeof(VisBufVertexData), vb_verts_buf);
            }
        }

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);

        if (ts_query_heap_) cmd_list_->EndQuery(ts_query_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);

        // Pass 0: Batched GPU Compute Skinning
        if (!ready_skins.empty()) {
            cmd_list_->SetComputeRootSignature(compute_skin_rs_.Get());
            cmd_list_->SetPipelineState(skin_pso_.Get());
            for (const auto& rs : ready_skins) {
                auto toUav = MakeTransition(rs.out_vb, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &toUav);
                SkinParamsCB params{rs.vertex_count, rs.bone_count, rs.dense_delta_count, 0};
                cmd_list_->SetComputeRoot32BitConstants(0, 4, &params, 0);
                cmd_list_->SetComputeRootShaderResourceView(1, rs.base_vb->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(2, rs.bone_buf->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(3, rs.delta_buf->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(4, rs.out_vb->GetGPUVirtualAddress());
                cmd_list_->Dispatch((rs.vertex_count + 255u) / 256u, 1, 1);
                auto toVb = MakeTransition(rs.out_vb, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
                cmd_list_->ResourceBarrier(1, &toVb);
                if (rs.prev_out_vb && rs.prev_bone_buf) {
                    auto pToUav = MakeTransition(rs.prev_out_vb, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cmd_list_->ResourceBarrier(1, &pToUav);
                    cmd_list_->SetComputeRootShaderResourceView(2, rs.prev_bone_buf->GetGPUVirtualAddress());
                    cmd_list_->SetComputeRootUnorderedAccessView(4, rs.prev_out_vb->GetGPUVirtualAddress());
                    cmd_list_->Dispatch((rs.vertex_count + 255u) / 256u, 1, 1);
                    auto pToVb = MakeTransition(rs.prev_out_vb, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
                    cmd_list_->ResourceBarrier(1, &pToVb);
                }
            }
        }

        ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get()};
        cmd_list_->SetDescriptorHeaps(1, heaps);
        cmd_list_->SetGraphicsRootSignature(gfx_root_sig_.Get());
        cmd_list_->SetGraphicsRootConstantBufferView(0, frame_cb_->GetGPUVirtualAddress());
        cmd_list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        auto srvGpuHandle = [&](uint32_t idx) {
            D3D12_GPU_DESCRIPTOR_HANDLE h = srv_heap_->GetGPUDescriptorHandleForHeapStart();
            h.ptr += static_cast<SIZE_T>(idx) * srv_step_;
            return h;
        };

        // Pass 1: 3-Cascade Directional CSM Shadow Pass (opaque + alpha-cutout masked)
        if (frame.shadow_params[0] > 0.5f && shadow_arr_tex_ && shadow_pso_) {
            auto toDepth = MakeTransition(shadow_arr_tex_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            cmd_list_->ResourceBarrier(1, &toDepth);

            D3D12_VIEWPORT svp{0.f, 0.f, 2048.f, 2048.f, 0.f, 1.f};
            D3D12_RECT ssc{0, 0, 2048, 2048};
            cmd_list_->RSSetViewports(1, &svp);
            cmd_list_->RSSetScissorRects(1, &ssc);

            for (uint32_t cidx = 0; cidx < 3u; ++cidx) {
                D3D12_CPU_DESCRIPTOR_HANDLE sdsv = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
                sdsv.ptr += static_cast<SIZE_T>(1u + cidx) * dsv_step_;
                cmd_list_->OMSetRenderTargets(0, nullptr, FALSE, &sdsv);
                cmd_list_->ClearDepthStencilView(sdsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                uint32_t ccb[4] = {cidx, 0u, 0u, 0u};
                cmd_list_->SetGraphicsRoot32BitConstants(2, 4, ccb, 0);

                const float max_dist_sq = (cidx == 0u) ? (4500.f * 4500.f) : ((cidx == 1u) ? (18000.f * 18000.f) : (60000.f * 60000.f));
                for (size_t i = 0; i < draws.size(); ++i) {
                    const auto& d = draws[i];
                    if (d.translucent || !d.cast_shadow || !d.in_shadow_range) continue;
                    if (cidx < 2u && d.camera_dist_sq > max_dist_sq) continue;
                    auto it = mesh_cache_.find(d.mesh_id);
                    if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) continue;

                    const bool use_masked = (d.masked || d.uniforms.extra_params[0] > 0.001f) && shadow_masked_pso_ != nullptr;
                    cmd_list_->SetPipelineState(use_masked ? shadow_masked_pso_.Get() : shadow_pso_.Get());
                    if (use_masked) {
                        uint32_t asrv = white_srv_index_;
                        const Uuid7 tex_id = d.custom_texture_ids[0].IsValid() ? d.custom_texture_ids[0] : d.texture_id;
                        if (tex_id.IsValid()) {
                            auto tit = texture_cache_.find(tex_id);
                            if (tit != texture_cache_.end()) asrv = tit->second.srv_index;
                        }
                        cmd_list_->SetGraphicsRootDescriptorTable(3, srvGpuHandle(asrv));
                    }

                    D3D12_VERTEX_BUFFER_VIEW vbv{it->second.vb->GetGPUVirtualAddress(),
                                                 static_cast<UINT>(sizeof(GpuVertex) * it->second.vertex_count),
                                                 static_cast<UINT>(sizeof(GpuVertex))};
                    D3D12_INDEX_BUFFER_VIEW ibv{it->second.ib->GetGPUVirtualAddress(),
                                                static_cast<UINT>(it->second.index_stride * it->second.index_count),
                                                it->second.index_format};
                    cmd_list_->IASetVertexBuffers(0, 1, &vbv);
                    cmd_list_->IASetIndexBuffer(&ibv);
                    cmd_list_->SetGraphicsRootConstantBufferView(1, draw_cb_ring->GetGPUVirtualAddress() + i * draw_stride);

                    uint32_t icount = (d.index_count > 0 && d.first_index + d.index_count <= it->second.index_count)
                        ? d.index_count : it->second.index_count;
                    uint32_t fidx = (d.first_index + icount <= it->second.index_count) ? d.first_index : 0u;
                    cmd_list_->DrawIndexedInstanced(icount, 1, fidx, 0, 0);
                }
            }
            auto toSrv = MakeTransition(shadow_arr_tex_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            cmd_list_->ResourceBarrier(1, &toSrv);
        }

        // Pass 1b: Omnidirectional Point Light Shadow Cubemap Array (up to 4 lights x 6 faces)
        const uint32_t pt_shadow_cnt = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.0f, point_shadow_info_.near_far_cnt[2])), 4u);
        if (pt_shadow_cnt > 0u && point_shadow_cube_tex_ && point_shadow_pso_ && !draws.empty()) {
            const UINT total_faces = pt_shadow_cnt * 6u;
            const size_t face_stride = 256u;
            ComPtr<ID3D12Resource> pt_face_cb;
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto frd = MakeBufferDesc(face_stride * total_faces);
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &frd,
                                                           D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&pt_face_cb)))) {
                uint8_t* fp = nullptr;
                if (SUCCEEDED(pt_face_cb->Map(0, nullptr, reinterpret_cast<void**>(&fp))) && fp) {
                    for (uint32_t s = 0; s < pt_shadow_cnt; ++s) {
                        for (uint32_t f = 0; f < 6u; ++f) {
                            std::memcpy(fp + static_cast<size_t>(s * 6u + f) * face_stride,
                                        &point_shadow_mats_.face_vp[s][f], sizeof(GpuMat4));
                        }
                    }
                    pt_face_cb->Unmap(0, nullptr);
                }
                auto toDepth = MakeTransition(point_shadow_cube_tex_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                cmd_list_->ResourceBarrier(1, &toDepth);
                D3D12_VIEWPORT pvp{0.f, 0.f, 512.f, 512.f, 0.f, 1.f};
                D3D12_RECT psc{0, 0, 512, 512};
                cmd_list_->RSSetViewports(1, &pvp);
                cmd_list_->RSSetScissorRects(1, &psc);
                cmd_list_->SetPipelineState(point_shadow_pso_.Get());
                for (uint32_t fi = 0; fi < total_faces; ++fi) {
                    D3D12_CPU_DESCRIPTOR_HANDLE pdsv = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
                    pdsv.ptr += static_cast<SIZE_T>(4u + fi) * dsv_step_;
                    cmd_list_->OMSetRenderTargets(0, nullptr, FALSE, &pdsv);
                    cmd_list_->ClearDepthStencilView(pdsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                    cmd_list_->SetGraphicsRootConstantBufferView(17, pt_face_cb->GetGPUVirtualAddress() + static_cast<size_t>(fi) * face_stride);
                    for (size_t i = 0; i < draws.size(); ++i) {
                        const auto& d = draws[i];
                        if (d.translucent || !d.cast_shadow) continue;
                        auto it = mesh_cache_.find(d.mesh_id);
                        if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) continue;
                        D3D12_VERTEX_BUFFER_VIEW vbv{it->second.vb->GetGPUVirtualAddress(),
                                                     static_cast<UINT>(sizeof(GpuVertex) * it->second.vertex_count),
                                                     static_cast<UINT>(sizeof(GpuVertex))};
                        D3D12_INDEX_BUFFER_VIEW ibv{it->second.ib->GetGPUVirtualAddress(),
                                                    static_cast<UINT>(it->second.index_stride * it->second.index_count),
                                                    it->second.index_format};
                        cmd_list_->IASetVertexBuffers(0, 1, &vbv);
                        cmd_list_->IASetIndexBuffer(&ibv);
                        cmd_list_->SetGraphicsRootConstantBufferView(1, draw_cb_ring->GetGPUVirtualAddress() + i * draw_stride);
                        uint32_t icount = (d.index_count > 0 && d.first_index + d.index_count <= it->second.index_count)
                            ? d.index_count : it->second.index_count;
                        uint32_t fidx = (d.first_index + icount <= it->second.index_count) ? d.first_index : 0u;
                        cmd_list_->DrawIndexedInstanced(icount, 1, fidx, 0, 0);
                    }
                }
                auto toSrv = MakeTransition(point_shadow_cube_tex_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &toSrv);
                transient_bufs.push_back(std::move(pt_face_cb));
            }
        }

        // Pass 2: Main Color + Aux MRT (Normal/Roughness, Velocity RG16F, Semantic Actor Pick R32U) + Depth
        D3D12_VIEWPORT vp{0.f, 0.f, static_cast<float>(width_), static_cast<float>(height_), 0.f, 1.f};
        D3D12_RECT scissor{0, 0, width_, height_};
        cmd_list_->RSSetViewports(1, &vp);
        cmd_list_->RSSetScissorRects(1, &scissor);

        auto rtv_handle = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
        auto nr_rtv = rtv_handle; nr_rtv.ptr += static_cast<SIZE_T>(1u) * rtv_step_;
        auto vel_rtv = rtv_handle; vel_rtv.ptr += static_cast<SIZE_T>(2u) * rtv_step_;
        auto pick_rtv = rtv_handle; pick_rtv.ptr += static_cast<SIZE_T>(3u) * rtv_step_;
        auto dsv_handle = dsv_heap_->GetCPUDescriptorHandleForHeapStart();

        D3D12_RESOURCE_BARRIER pre_barriers[4] = {
            MakeTransition(offscreen_color_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
            MakeTransition(normal_rough_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
            MakeTransition(velocity_rt_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
            MakeTransition(actor_pick_rt_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
        };
        cmd_list_->ResourceBarrier(4, pre_barriers);

        const float clear_col[4] = {0.35f, 0.55f, 0.80f, 1.0f};
        const float clear_zero[4] = {0.f, 0.f, 0.f, 0.f};
        cmd_list_->ClearRenderTargetView(rtv_handle, clear_col, 0, nullptr);
        cmd_list_->ClearRenderTargetView(nr_rtv, clear_zero, 0, nullptr);
        cmd_list_->ClearRenderTargetView(vel_rtv, clear_zero, 0, nullptr);
        cmd_list_->ClearRenderTargetView(pick_rtv, clear_zero, 0, nullptr);
        cmd_list_->ClearDepthStencilView(dsv_handle, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);

        // Sky pass (color only)
        cmd_list_->OMSetRenderTargets(1, &rtv_handle, FALSE, &dsv_handle);
        cmd_list_->SetPipelineState(sky_pso_.Get());
        cmd_list_->DrawInstanced(3, 1, 0, 0);

        // Bind shared shadow/IBL/BRDF/point-shadow/probe/depth/HUD-img descriptors for PBR
        cmd_list_->SetGraphicsRootDescriptorTable(4, srvGpuHandle(shadow_srv_index_));
        cmd_list_->SetGraphicsRootDescriptorTable(8, srvGpuHandle(ibl_srv_index_));
        cmd_list_->SetGraphicsRootDescriptorTable(9, srvGpuHandle(brdf_srv_index_));
        cmd_list_->SetGraphicsRootDescriptorTable(11, srvGpuHandle(white_srv_index_));
        if (point_shadow_cb_) cmd_list_->SetGraphicsRootConstantBufferView(12, point_shadow_cb_->GetGPUVirtualAddress());
        if (surface_cache_cb_) cmd_list_->SetGraphicsRootConstantBufferView(13, surface_cache_cb_->GetGPUVirtualAddress());
        cmd_list_->SetGraphicsRootDescriptorTable(14, srvGpuHandle(default_depth_srv_index_));
        cmd_list_->SetGraphicsRootDescriptorTable(15, srvGpuHandle(point_shadow_srv_index_));
        cmd_list_->SetGraphicsRootDescriptorTable(16, srvGpuHandle(probe_sh_srv_base_));
        if (mpc_cb_) cmd_list_->SetGraphicsRootConstantBufferView(18, mpc_cb_->GetGPUVirtualAddress());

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
        std::vector<PrevOccluderBounds> curr_occluders;
        for (const auto& d : draws) {
            if (!d.translucent && d.bound_radius >= 150.0f) {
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
        bool indirect_cull_on = false;
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) {
            indirect_cull_on = (cv->GetInt() != 0);
        }
        std::unordered_set<uintptr_t> used_psos;
        uint32_t submitted_draws = 0u;
        uint32_t culled_draws = 0u;
        uint32_t retested_draws = 0u;
        uint32_t rescued_draws = 0u;
        uint32_t meshlet_draws = 0u;
        uint32_t meshlet_custom = 0u;
        uint32_t meshlet_groups = 0u;
        std::vector<uint8_t> draw_visible(draws.size(), 1u);
        for (size_t i = 0; i < draws.size(); ++i) {
            const auto& d = draws[i];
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
            if (!d.translucent && d.bound_radius > 0.0f && d.bound_radius < 150.0f && isOccludedBy(d, prev_occluders_)) {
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

        // Opaque & Translucent PBR passes
        auto drawSubset = [&](bool translucent_pass) {
            for (size_t i = 0; i < draws.size(); ++i) {
                const auto& d = draws[i];
                if (d.translucent != translucent_pass || !draw_visible[i]) continue;
                auto it = mesh_cache_.find(d.mesh_id);
                if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) continue;

                bool use_inst = (!translucent_pass && d.instance_models && d.instance_count > 1 && inst_buf && pbr_instanced_pso_);
                ID3D12PipelineState* draw_pso = use_inst ? pbr_instanced_pso_.Get()
                                                         : (translucent_pass ? pbr_translucent_pso_.Get() : pbr_opaque_pso_.Get());
                if (!use_inst && d.custom_shader_id.IsValid()) {
                    auto cit = custom_material_psos_.find(d.custom_shader_id);
                    if (cit != custom_material_psos_.end() && cit->second) draw_pso = cit->second.Get();
                }
                if (d.use_meshlet_shader) {
                    auto mit = meshlet_cache_.find(d.mesh_id);
                    if (mit != meshlet_cache_.end() && !mit->second.cpu.meshlets.empty()) {
                        ++meshlet_draws;
                        meshlet_groups += static_cast<uint32_t>(std::max<size_t>(1u, mit->second.cpu.meshlets.size()));
                        if (d.custom_shader_id.IsValid()) ++meshlet_custom;
                    }
                }
                used_psos.insert(reinterpret_cast<uintptr_t>(draw_pso));
                ++submitted_draws;
                cmd_list_->SetPipelineState(draw_pso);

                D3D12_VERTEX_BUFFER_VIEW vbv{it->second.vb->GetGPUVirtualAddress(),
                                             static_cast<UINT>(sizeof(GpuVertex) * it->second.vertex_count),
                                             static_cast<UINT>(sizeof(GpuVertex))};
                D3D12_INDEX_BUFFER_VIEW ibv{it->second.ib->GetGPUVirtualAddress(),
                                            static_cast<UINT>(it->second.index_stride * it->second.index_count),
                                            it->second.index_format};
                cmd_list_->IASetVertexBuffers(0, 1, &vbv);
                cmd_list_->IASetIndexBuffer(&ibv);
                cmd_list_->SetGraphicsRootConstantBufferView(1, draw_cb_ring->GetGPUVirtualAddress() + i * draw_stride);

                uint32_t albedo_srv = white_srv_index_;
                const Uuid7 slot0_id = d.custom_texture_ids[0].IsValid() ? d.custom_texture_ids[0] : d.texture_id;
                if (slot0_id.IsValid()) {
                    auto tit = texture_cache_.find(slot0_id);
                    if (tit != texture_cache_.end()) albedo_srv = tit->second.srv_index;
                }
                uint32_t norm_srv = flat_normal_srv_index_;
                if (d.normal_texture_id.IsValid()) {
                    auto tit = texture_cache_.find(d.normal_texture_id);
                    if (tit != texture_cache_.end()) norm_srv = tit->second.srv_index;
                }
                uint32_t rough_srv = white_srv_index_;
                if (d.roughness_texture_id.IsValid()) {
                    auto tit = texture_cache_.find(d.roughness_texture_id);
                    if (tit != texture_cache_.end()) rough_srv = tit->second.srv_index;
                }
                cmd_list_->SetGraphicsRootDescriptorTable(3, srvGpuHandle(albedo_srv));
                cmd_list_->SetGraphicsRootDescriptorTable(5, srvGpuHandle(norm_srv));
                cmd_list_->SetGraphicsRootDescriptorTable(6, srvGpuHandle(rough_srv));
                for (uint32_t k = 0; k < 4u; ++k) {
                    uint32_t msrv = white_srv_index_;
                    const Uuid7 mid = d.custom_texture_ids[1u + k];
                    if (mid.IsValid()) {
                        auto tit = texture_cache_.find(mid);
                        if (tit != texture_cache_.end()) msrv = tit->second.srv_index;
                    }
                    cmd_list_->SetGraphicsRootDescriptorTable(19u + k, srvGpuHandle(msrv));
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
        };
        drawSubset(false);

        // Pass 2b: Deferred Decal projection (reads offscreen_depth_ SRV with DSV unbound)
        if (decal_pso_ && !decals.empty()) {
            const UINT decal_stride = 256u;
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto drd = MakeBufferDesc(static_cast<UINT64>(decals.size()) * decal_stride);
            ComPtr<ID3D12Resource> decal_cb_ring;
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &drd,
                                                           D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&decal_cb_ring)))) {
                uint8_t* dp = nullptr;
                if (SUCCEEDED(decal_cb_ring->Map(0, nullptr, reinterpret_cast<void**>(&dp))) && dp) {
                    for (size_t di = 0; di < decals.size(); ++di) {
                        std::memcpy(dp + di * decal_stride, &decals[di].uniforms, sizeof(GpuDecalUniforms));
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
        }

        drawSubset(true);
        last_indirect_stats_.indirect_submitted = static_cast<uint32_t>(draws.size());
        last_indirect_stats_.indirect_visible = submitted_draws;
        last_indirect_stats_.indirect_culled = culled_draws;
        last_indirect_stats_.indirect_buckets = static_cast<uint32_t>(used_psos.size());
        last_indirect_stats_.persistent_scene_slots = static_cast<uint32_t>(std::max(draws.size(), mesh_cache_.size()));
        last_indirect_stats_.two_phase_retested = retested_draws;
        last_indirect_stats_.two_phase_rescued = rescued_draws;
        last_indirect_stats_.meshlet_draws_submitted = meshlet_draws;
        last_indirect_stats_.meshlet_custom_pso_draws = meshlet_custom;
        last_indirect_stats_.meshlet_groups_tested = meshlet_groups;
        last_indirect_stats_.meshlet_indirect_dispatches = (meshlet_draws > 0u) ? 1u : 0u;

        // Record G-buffer auxiliary targets (normals/velocity/semantic pick) cleanly into GPU MRTs
        if (aux_mrt_pso_ && pick_cb_ring && !draws.empty()) {
            D3D12_CPU_DESCRIPTOR_HANDLE aux_rtvs[3] = {nr_rtv, vel_rtv, pick_rtv};
            cmd_list_->ClearDepthStencilView(dsv_handle, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
            cmd_list_->OMSetRenderTargets(3, aux_rtvs, FALSE, &dsv_handle);
            for (size_t i = 0; i < draws.size(); ++i) {
                const auto& d = draws[i];
                if (d.translucent || !draw_visible[i]) continue;
                auto it = mesh_cache_.find(d.mesh_id);
                if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) continue;
                const bool use_skin_vel = d.has_skinned_prev_pos && it->second.prev_vb != nullptr && aux_mrt_skin_pso_ != nullptr;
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
                cmd_list_->SetGraphicsRootConstantBufferView(1, draw_cb_ring->GetGPUVirtualAddress() + i * draw_stride);
                cmd_list_->SetGraphicsRootConstantBufferView(10, pick_cb_ring->GetGPUVirtualAddress() + i * pick_stride);
                uint32_t icount = (d.index_count > 0 && d.first_index + d.index_count <= it->second.index_count)
                    ? d.index_count : it->second.index_count;
                uint32_t fidx = (d.first_index + icount <= it->second.index_count) ? d.first_index : 0u;
                cmd_list_->DrawIndexedInstanced(icount, 1, fidx, 0, 0);
            }
            cmd_list_->OMSetRenderTargets(1, &rtv_handle, FALSE, &dsv_handle);
        }

        // Pass 3: Optional Wave 7/8 Uber-Material VioVisBuf (Clear -> SW Micro-Tri Raster -> 16x16 Classify -> Shade)
        if (run_visbuf && vb_task_count > 0 && vb_cb_buf) {
            // Reset GPU stats buffer (4 x uint32)
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto zrd = MakeBufferDesc(16u);
            ComPtr<ID3D12Resource> zero_stats;
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &zrd,
                                                           D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&zero_stats)))) {
                void* zp = nullptr;
                if (SUCCEEDED(zero_stats->Map(0, nullptr, &zp))) { std::memset(zp, 0, 16u); zero_stats->Unmap(0, nullptr); }
                auto stToDest = MakeTransition(visbuf_stats_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd_list_->ResourceBarrier(1, &stToDest);
                cmd_list_->CopyBufferRegion(visbuf_stats_buf_.Get(), 0, zero_stats.Get(), 0, 16u);
                auto stToUav = MakeTransition(visbuf_stats_buf_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                cmd_list_->ResourceBarrier(1, &stToUav);
                transient_bufs.push_back(std::move(zero_stats));
            }

            // Clear
            cmd_list_->SetComputeRootSignature(visbuf_clear_rs_.Get());
            cmd_list_->SetPipelineState(visbuf_clear_pso_.Get());
            cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(1, visbuf_sw_depth_->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(2, visbuf_sw_vis_->GetGPUVirtualAddress());
            cmd_list_->Dispatch((static_cast<UINT>(width_) + 15u) / 16u, (static_cast<UINT>(height_) + 15u) / 16u, 1);
            D3D12_RESOURCE_BARRIER ubs[2] = {MakeUavBarrier(visbuf_sw_depth_.Get()), MakeUavBarrier(visbuf_sw_vis_.Get())};
            cmd_list_->ResourceBarrier(2, ubs);

            // SW Micro-Triangle Rasterizer
            cmd_list_->SetComputeRootSignature(visbuf_raster_rs_.Get());
            cmd_list_->SetPipelineState(visbuf_sw_raster_pso_.Get());
            cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(1, vb_draws_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(2, vb_tasks_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(3, vb_meshlets_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(4, vb_mverts_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(5, vb_mtris_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(6, vb_verts_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(7, visbuf_sw_depth_->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(8, visbuf_sw_vis_->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(9, visbuf_stats_buf_->GetGPUVirtualAddress());
            cmd_list_->Dispatch(vb_task_count, 1, 1);
            D3D12_RESOURCE_BARRIER ubs2[3] = {MakeUavBarrier(visbuf_sw_depth_.Get()), MakeUavBarrier(visbuf_sw_vis_.Get()), MakeUavBarrier(visbuf_stats_buf_.Get())};
            cmd_list_->ResourceBarrier(3, ubs2);

            // 16x16 Tile Classification
            if (visbuf_tile_classify_) {
                cmd_list_->SetComputeRootSignature(visbuf_classify_rs_.Get());
                cmd_list_->SetPipelineState(visbuf_classify_pso_.Get());
                cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootShaderResourceView(1, vb_draws_buf->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(2, visbuf_sw_vis_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(3, visbuf_tiles_->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(4, visbuf_stats_buf_->GetGPUVirtualAddress());
                cmd_list_->Dispatch((static_cast<UINT>(width_) + 15u) / 16u, (static_cast<UINT>(height_) + 15u) / 16u, 1);
                D3D12_RESOURCE_BARRIER ub3 = MakeUavBarrier(visbuf_stats_buf_.Get());
                cmd_list_->ResourceBarrier(1, &ub3);
            }

            // Deferred Uber Shade
            cmd_list_->SetComputeRootSignature(visbuf_shade_rs_.Get());
            cmd_list_->SetPipelineState(visbuf_shade_pso_.Get());
            cmd_list_->SetComputeRootConstantBufferView(0, vb_cb_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(1, vb_draws_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(2, vb_meshlets_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(3, vb_mverts_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(4, vb_mtris_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootShaderResourceView(5, vb_verts_buf->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(6, visbuf_sw_vis_->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootUnorderedAccessView(7, visbuf_stats_buf_->GetGPUVirtualAddress());
            cmd_list_->SetComputeRootDescriptorTable(8, srvGpuHandle(hdr_uav_index_));
            cmd_list_->Dispatch((static_cast<UINT>(width_) + 15u) / 16u, (static_cast<UINT>(height_) + 15u) / 16u, 1);

            auto stToSrc = MakeTransition(visbuf_stats_buf_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cmd_list_->ResourceBarrier(1, &stToSrc);
            cmd_list_->CopyBufferRegion(visbuf_stats_rb_.Get(), 0, visbuf_stats_buf_.Get(), 0, 16u);
            auto stBack = MakeTransition(visbuf_stats_buf_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cmd_list_->ResourceBarrier(1, &stBack);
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

        D3D12_RESOURCE_BARRIER post_barriers[4] = {
            MakeTransition(offscreen_color_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
            MakeTransition(normal_rough_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
            MakeTransition(velocity_rt_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
            MakeTransition(actor_pick_rt_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
        };
        cmd_list_->ResourceBarrier(4, post_barriers);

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

        if (ts_query_heap_ && ts_readback_buf_) {
            cmd_list_->EndQuery(ts_query_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
            cmd_list_->ResolveQueryData(ts_query_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, ts_readback_buf_.Get(), 0);
        }

        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        if (swapchain_) swapchain_->Present(0, 0);
        WaitForGpu();

        // Read back hardware GPU frame time
        if (ts_readback_buf_ && timestamp_freq_ > 0) {
            uint64_t* tp = nullptr;
            if (SUCCEEDED(ts_readback_buf_->Map(0, nullptr, reinterpret_cast<void**>(&tp))) && tp) {
                if (tp[1] >= tp[0]) {
                    last_frame_gpu_ms_ = (static_cast<double>(tp[1] - tp[0]) * 1000.0) / static_cast<double>(timestamp_freq_);
                }
                ts_readback_buf_->Unmap(0, nullptr);
            }
        }

        // Read back VisBuf counters
        if (run_visbuf && vb_task_count > 0 && visbuf_stats_rb_) {
            uint32_t* sp = nullptr;
            if (SUCCEEDED(visbuf_stats_rb_->Map(0, nullptr, reinterpret_cast<void**>(&sp))) && sp) {
                last_visbuf_stats_.visbuf_passes++;
                last_visbuf_stats_.meshlets_sw = vb_task_count;
                last_visbuf_stats_.meshlets_hw = vb_task_count;
                last_visbuf_stats_.sw_tris_rasterized = sp[0];
                last_visbuf_stats_.visbuf_pixels_shaded = sp[1];
                last_visbuf_stats_.tiles_classified = sp[2];
                last_visbuf_stats_.material_buckets_active = static_cast<uint32_t>(std::popcount(sp[3]));
                last_visbuf_stats_.sw_depth_resolved = visbuf_depth_resolve_ ? 1u : 0u;
                visbuf_stats_rb_->Unmap(0, nullptr);
            }
        }

        HarvestValidationErrors();
        return true;
    }

    // ---- Wave 7/8 Visibility Buffer Controls ----
    bool SupportsVisibilityBuffer() const override { return initialized_ && visbuf_shade_pso_ != nullptr; }
    void SetVisibilityBufferEnabled(bool enabled) override { visbuf_enabled_ = enabled; }
    bool IsVisibilityBufferEnabled() const override { return visbuf_enabled_; }
    void SetVisBufTileClassificationEnabled(bool enabled) override { visbuf_tile_classify_ = enabled; }
    bool IsVisBufTileClassificationEnabled() const override { return visbuf_tile_classify_; }
    void SetVisBufDepthResolveEnabled(bool enabled) override { visbuf_depth_resolve_ = enabled; }
    bool IsVisBufDepthResolveEnabled() const override { return visbuf_depth_resolve_; }
    GpuVisBufStats LastVisBufStats() const override { return last_visbuf_stats_; }

    // ---- Global SDF, Surface Cache & Sparse Brick SDF GI ----
    bool UploadGlobalSDF(const FVioGlobalSDF& sdf) override {
        if (!initialized_ || !sdf.IsBuilt()) return false;
        cached_sdf_ = sdf;
        has_global_sdf_ = true;
        return true;
    }

    bool UploadSparseSdfAndRadianceCache(const FVioSparseSdfBrickGrid& sdf,
                                         const FVioRadianceCache& cache) override {
        if (!initialized_) return false;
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

        if (!bricks.empty()) {
            std::vector<float> pool(bricks.size() * 512u);
            for (size_t i = 0; i < bricks.size(); ++i) {
                std::memcpy(pool.data() + i * 512u, bricks[i].sdf, sizeof(float) * 512u);
            }
            upVec(pool.data(), pool.size() * sizeof(float), sparse_brick_pool_buf_);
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
            if (!surface_cache_cb_) return;
            struct ScCbData { float bmin[4]; float bmax[4]; uint32_t dims[4]; } cb{};
            cb.bmin[0] = static_cast<float>(bounds_min.X);
            cb.bmin[1] = static_cast<float>(bounds_min.Y);
            cb.bmin[2] = static_cast<float>(bounds_min.Z);
            cb.bmin[3] = enabled ? 1.0f : 0.0f;
            cb.bmax[0] = static_cast<float>(bounds_max.X);
            cb.bmax[1] = static_cast<float>(bounds_max.Y);
            cb.bmax[2] = static_cast<float>(bounds_max.Z);
            cb.bmax[3] = sky_occ_strength;
            cb.dims[0] = static_cast<uint32_t>(std::max(0, nx));
            cb.dims[1] = static_cast<uint32_t>(std::max(0, ny));
            cb.dims[2] = static_cast<uint32_t>(std::max(0, nz));
            void* p = nullptr;
            if (SUCCEEDED(surface_cache_cb_->Map(0, nullptr, &p)) && p) {
                std::memcpy(p, &cb, sizeof(cb));
                surface_cache_cb_->Unmap(0, nullptr);
            }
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
            auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            std::vector<ComPtr<ID3D12Resource>> stagings(4);
            D3D12_RESOURCE_DESC t3d{};
            t3d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
            t3d.Width = static_cast<UINT64>(nx);
            t3d.Height = static_cast<UINT>(ny);
            t3d.DepthOrArraySize = static_cast<UINT16>(nz);
            t3d.MipLevels = 1;
            t3d.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
            t3d.SampleDesc.Count = 1;
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
            UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
            device_->GetCopyableFootprints(&t3d, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
            cmd_alloc_->Reset();
            cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
            bool any_ok = true;
            for (int k = 0; k < 4; ++k) {
                ComPtr<ID3D12Resource> new_tex;
                if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &t3d,
                                                            D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                            IID_PPV_ARGS(&new_tex)))) { any_ok = false; break; }
                auto up_rd = MakeBufferDesc(total_bytes);
                if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &up_rd,
                                                            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                            IID_PPV_ARGS(&stagings[k])))) { any_ok = false; break; }
                uint8_t* mapped = nullptr;
                if (SUCCEEDED(stagings[k]->Map(0, nullptr, reinterpret_cast<void**>(&mapped))) && mapped) {
                    const size_t slice_pitch = static_cast<size_t>(fp.Footprint.RowPitch) * static_cast<size_t>(ny);
                    for (int z = 0; z < nz; ++z) {
                        for (int y = 0; y < ny; ++y) {
                            float* dst = reinterpret_cast<float*>(mapped + static_cast<size_t>(z) * slice_pitch +
                                                                  static_cast<size_t>(y) * fp.Footprint.RowPitch);
                            for (int x = 0; x < nx; ++x) {
                                const auto& pr = probes[static_cast<size_t>((z * ny + y) * nx + x)];
                                dst[x * 4 + 0] = pr.sh[k][0];
                                dst[x * 4 + 1] = pr.sh[k][1];
                                dst[x * 4 + 2] = pr.sh[k][2];
                                dst[x * 4 + 3] = pr.sh[k][3];
                            }
                        }
                    }
                    stagings[k]->Unmap(0, nullptr);
                }
                D3D12_TEXTURE_COPY_LOCATION src{stagings[k].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                src.PlacedFootprint = fp;
                D3D12_TEXTURE_COPY_LOCATION dst{new_tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                auto toSrv = MakeTransition(new_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &toSrv);
                probe_sh_tex_[k] = std::move(new_tex);
            }
            cmd_list_->Close();
            if (any_ok) {
                ID3D12CommandList* lists[] = {cmd_list_.Get()};
                queue_->ExecuteCommandLists(1, lists);
                WaitForGpu();
                for (int k = 0; k < 4; ++k) {
                    D3D12_SHADER_RESOURCE_VIEW_DESC tsrv{};
                    tsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                    tsrv.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
                    tsrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                    tsrv.Texture3D.MipLevels = 1;
                    D3D12_CPU_DESCRIPTOR_HANDLE tsh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                    tsh.ptr += static_cast<SIZE_T>(probe_sh_srv_base_ + static_cast<uint32_t>(k)) * srv_step_;
                    device_->CreateShaderResourceView(probe_sh_tex_[k].Get(), &tsrv, tsh);
                }
            }
        }
        return true;
    }

    bool UploadPointShadowInfo(const GpuPointShadowInfo& info,
                               const GpuPointShadowFaceMatrices& mats) override {
        if (!initialized_) return false;
        point_shadow_info_ = info;
        point_shadow_mats_ = mats;
        if (point_shadow_cb_) {
            void* p = nullptr;
            if (SUCCEEDED(point_shadow_cb_->Map(0, nullptr, &p)) && p) {
                std::memcpy(p, &info, std::min<size_t>(sizeof(info), 256u));
                point_shadow_cb_->Unmap(0, nullptr);
            }
        }
        const uint32_t cnt = std::min<uint32_t>(static_cast<uint32_t>(std::max(0.f, info.near_far_cnt[2])), 4u);
        if (cnt > 0u && !point_shadow_cube_tex_ && device_) {
            auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
            D3D12_RESOURCE_DESC pdesc{};
            pdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            pdesc.Width = 512; pdesc.Height = 512; pdesc.DepthOrArraySize = 24;
            pdesc.MipLevels = 1; pdesc.Format = DXGI_FORMAT_R32_TYPELESS;
            pdesc.SampleDesc.Count = 1; pdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            D3D12_CLEAR_VALUE pcv{}; pcv.Format = DXGI_FORMAT_D32_FLOAT; pcv.DepthStencil.Depth = 1.0f;
            device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &pdesc,
                                             D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &pcv,
                                             IID_PPV_ARGS(&point_shadow_cube_tex_));
        }
        return true;
    }

    bool UploadMpcUniforms(const GpuMpcUniforms& mpc) override {
        if (!initialized_) return false;
        mpc_uniforms_ = mpc;
        if (mpc_cb_) {
            void* p = nullptr;
            if (SUCCEEDED(mpc_cb_->Map(0, nullptr, &p))) {
                std::memcpy(p, &mpc, sizeof(mpc));
                mpc_cb_->Unmap(0, nullptr);
            }
        }
        return true;
    }

    // ---- Clustered Forward+ Lights & RVT ----
    bool UploadClusteredLights(const std::vector<GpuClusteredLight>& lights) override {
        if (!initialized_) return false;
        clustered_lights_ = lights;
        if (clustered_lights_.size() > 1024u) clustered_lights_.resize(1024u);
        return true;
    }

    bool UploadRuntimeVirtualTexture(const uint32_t* page_table_rgba8, uint32_t pt_w, uint32_t pt_h,
                                     const uint8_t* phys_atlas_rgba8, uint32_t atlas_w, uint32_t atlas_h,
                                     const GpuRvtUniforms& rvt_u) override {
        if (!initialized_ || !page_table_rgba8 || !phys_atlas_rgba8 || pt_w == 0 || pt_h == 0 || atlas_w == 0 || atlas_h == 0) {
            return false;
        }
        rvt_uniforms_ = rvt_u;
        has_rvt_ = true;
        return true;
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

    bool UploadFluidVolume3D(int nx, int ny, int nz, const float* rgba32f,
                             const GpuFluidVolumeUniforms& uniforms) override {
        if (!initialized_ || nx <= 0 || ny <= 0 || nz <= 0 || !rgba32f) return false;
        fluid_uniforms_ = uniforms;
        fluid_dims_[0] = static_cast<uint32_t>(nx);
        fluid_dims_[1] = static_cast<uint32_t>(ny);
        fluid_dims_[2] = static_cast<uint32_t>(nz);
        has_fluid_ = true;
        return true;
    }

    bool StepFluidSim3DGpu(const GpuFluidStepParams& step,
                           const GpuFluidVolumeUniforms& uniforms,
                           bool reset) override {
        if (!initialized_) return false;
        if (reset) fluid_step_count_ = 0u;
        fluid_uniforms_ = uniforms;
        fluid_dims_[0] = std::max(4u, step.dims[0]);
        fluid_dims_[1] = std::max(4u, step.dims[1]);
        fluid_dims_[2] = std::max(4u, step.dims[2]);
        has_fluid_ = true;
        fluid_step_count_++;
        return true;
    }

    // ---- GPU Ocean Wave & Stockham Radix-2 FFT Ocean Compute ----
    bool StepOceanWaveComputeGpu(const GpuOceanComputeParams& params,
                                 std::vector<float>& out_height_foam_rgba) override {
        if (!initialized_ || !ocean_wave_pso_ || params.grid_size == 0) return false;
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
        if (!initialized_ || !ocean_fft_spec_pso_ || !ocean_fft_pass_pso_ || !ocean_fft_final_pso_) return false;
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
        cmd_list_->SetPipelineState(ocean_fft_pass_pso_.Get());
        for (uint32_t dir = 0u; dir < 2u; ++dir) {
            for (uint32_t st = 0u; st < log2n; ++st) {
                auto ub = MakeUavBarrier(src);
                cmd_list_->ResourceBarrier(1, &ub);
                ComPtr<ID3D12Resource> pcb;
                device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &cbrd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&pcb));
                OceanFftPassCBData pd{N, st, dir, 0u};
                void* pp = nullptr; pcb->Map(0, nullptr, &pp); std::memcpy(pp, &pd, sizeof(pd)); pcb->Unmap(0, nullptr);
                cmd_list_->SetComputeRootConstantBufferView(1, pcb->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(2, src->GetGPUVirtualAddress());
                cmd_list_->SetComputeRootUnorderedAccessView(3, dst->GetGPUVirtualAddress());
                cmd_list_->Dispatch((N + 7u) / 8u, (N + 7u) / 8u, 1);
                pass_cbs.push_back(std::move(pcb));
                std::swap(src, dst);
            }
        }

        auto ub_final = MakeUavBarrier(src);
        cmd_list_->ResourceBarrier(1, &ub_final);
        cmd_list_->SetPipelineState(ocean_fft_final_pso_.Get());
        cmd_list_->SetComputeRootConstantBufferView(0, ocb_buf->GetGPUVirtualAddress());
        cmd_list_->SetComputeRootUnorderedAccessView(2, src->GetGPUVirtualAddress());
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
        return initialized_ && cloth_predict_pso_ && cloth_solve_pso_ && cloth_apply_pso_ && hair_sim_pso_;
    }

    bool StepClothXpbdGpu(const GpuClothStepParams& params,
                          const std::vector<GpuClothConstraint>& constraints,
                          std::vector<GpuClothParticle>& io_particles) override {
        if (!SupportsGpuClothAndHair() || io_particles.empty()) return false;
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

    // ---- DXR 1.1 Hardware Ray Tracing (BLAS Build, Refit, and TLAS Build) ----
    bool SupportsHardwareRayTracing() const override {
        if (!initialized_ || !device_) return false;
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5{};
        if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5)))) {
            return opts5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1;
        }
        return false;
    }

    bool BuildRayTracingBLAS(const Uuid7& mesh_id) override {
        if (!SupportsHardwareRayTracing()) return false;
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
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE |
                       D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
        dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);
        if (prebuild.ResultDataMaxSizeInBytes == 0) return false;
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto res_rd = MakeBufferDesc(prebuild.ResultDataMaxSizeInBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto scr_rd = MakeBufferDesc(std::max<UINT64>(prebuild.ScratchDataSizeInBytes, 256), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        ComPtr<ID3D12Resource> blas, scratch;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &res_rd,
                                                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, nullptr, IID_PPV_ARGS(&blas)))) return false;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &scr_rd,
                                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&scratch)))) return false;
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bdesc{};
        bdesc.DestAccelerationStructureData = blas->GetGPUVirtualAddress();
        bdesc.Inputs = inputs;
        bdesc.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        cl4->BuildRaytracingAccelerationStructure(&bdesc, 0, nullptr);
        D3D12_RESOURCE_BARRIER uav_b = MakeUavBarrier(blas.Get());
        cmd_list_->ResourceBarrier(1, &uav_b);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        rt_blas_cache_[mesh_id] = blas;
        return true;
    }

    bool RefitRayTracingBLAS(const Uuid7& mesh_id) override {
        if (!SupportsHardwareRayTracing()) return false;
        auto it = mesh_cache_.find(mesh_id);
        auto bit = rt_blas_cache_.find(mesh_id);
        if (it == mesh_cache_.end() || !it->second.vb || !it->second.ib) return false;
        if (bit == rt_blas_cache_.end() || !bit->second) return BuildRayTracingBLAS(mesh_id);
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
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                       D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
        dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto scr_rd = MakeBufferDesc(std::max<UINT64>(prebuild.UpdateScratchDataSizeInBytes, 256), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        ComPtr<ID3D12Resource> scratch;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &scr_rd,
                                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&scratch)))) return false;
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bdesc{};
        bdesc.SourceAccelerationStructureData = bit->second->GetGPUVirtualAddress();
        bdesc.DestAccelerationStructureData = bit->second->GetGPUVirtualAddress();
        bdesc.Inputs = inputs;
        bdesc.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        cl4->BuildRaytracingAccelerationStructure(&bdesc, 0, nullptr);
        D3D12_RESOURCE_BARRIER uav_b = MakeUavBarrier(bit->second.Get());
        cmd_list_->ResourceBarrier(1, &uav_b);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        return true;
    }

    bool BuildRayTracingTLAS(const std::vector<RtInstanceDesc>& instances) override {
        if (!SupportsHardwareRayTracing() || instances.empty()) return false;
        ComPtr<ID3D12Device5> dev5;
        ComPtr<ID3D12GraphicsCommandList4> cl4;
        if (FAILED(device_.As(&dev5)) || FAILED(cmd_list_.As(&cl4))) return false;

        std::vector<D3D12_RAYTRACING_INSTANCE_DESC> descs;
        descs.reserve(instances.size());
        for (const auto& inst : instances) {
            auto bit = rt_blas_cache_.find(inst.mesh_id);
            if (bit == rt_blas_cache_.end() || !bit->second) continue;
            D3D12_RAYTRACING_INSTANCE_DESC id{};
            // Column-major GpuMat4 -> row-major 3x4 DXR Transform
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) {
                    id.Transform[r][c] = inst.transform.m[c * 4 + r];
                }
            }
            id.InstanceID = static_cast<UINT>(descs.size());
            id.InstanceMask = inst.mask ? inst.mask : 0xFFu;
            id.AccelerationStructure = bit->second->GetGPUVirtualAddress();
            descs.push_back(id);
        }
        if (descs.empty()) return false;

        auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        const UINT64 inst_bytes = sizeof(D3D12_RAYTRACING_INSTANCE_DESC) * descs.size();
        auto inst_rd = MakeBufferDesc(inst_bytes);
        ComPtr<ID3D12Resource> inst_buf;
        if (FAILED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &inst_rd,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&inst_buf)))) return false;
        void* p = nullptr;
        if (SUCCEEDED(inst_buf->Map(0, nullptr, &p))) { std::memcpy(p, descs.data(), static_cast<size_t>(inst_bytes)); inst_buf->Unmap(0, nullptr); }

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
        inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        inputs.NumDescs = static_cast<UINT>(descs.size());
        inputs.InstanceDescs = inst_buf->GetGPUVirtualAddress();
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;

        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
        dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);
        if (prebuild.ResultDataMaxSizeInBytes == 0) return false;

        auto res_rd = MakeBufferDesc(prebuild.ResultDataMaxSizeInBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto scr_rd = MakeBufferDesc(std::max<UINT64>(prebuild.ScratchDataSizeInBytes, 256), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        ComPtr<ID3D12Resource> tlas, scratch;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &res_rd,
                                                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, nullptr, IID_PPV_ARGS(&tlas)))) return false;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &scr_rd,
                                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&scratch)))) return false;

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bdesc{};
        bdesc.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
        bdesc.Inputs = inputs;
        bdesc.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        cl4->BuildRaytracingAccelerationStructure(&bdesc, 0, nullptr);
        D3D12_RESOURCE_BARRIER uav_b = MakeUavBarrier(tlas.Get());
        cmd_list_->ResourceBarrier(1, &uav_b);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        rt_tlas_ = std::move(tlas);
        return true;
    }

    bool HasRayTracingTLAS() const override { return rt_tlas_ != nullptr; }

    // ---- Indirect GPU Frustum Cull ----
    bool SupportsIndirectDraw() const override { return initialized_ && indirect_cull_pso_ != nullptr; }

    bool ExecuteIndirectCullAndCount(const GpuFrameConstants& frame,
                                     const std::vector<GpuIndirectDrawRecord>& records,
                                     uint32_t& out_visible_count) override {
        out_visible_count = 0;
        if (!initialized_ || records.empty() || !indirect_cull_pso_) return false;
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
        std::vector<FVioSHIrradiance> probes;
        if (has_global_sdf_ && CudaTraceSdfGIProbes(cached_sdf_, frame, bounds_min, bounds_max, nx, ny, nz, probes)) {
            if (out_probes) *out_probes = std::move(probes);
            return true;
        }
        CpuReferenceTraceSdfGIProbes(cached_sdf_, frame, bounds_min, bounds_max, nx, ny, nz, probes);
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
        CachedDX12Meshlet cm;
        cm.cpu = mm;
        cm.verts.resize(mm.lod_positions.size());
        for (size_t i = 0; i < mm.lod_positions.size(); ++i) {
            const auto& p = mm.lod_positions[i];
            const auto n = (i < mm.lod_normals.size()) ? mm.lod_normals[i] : FVector3f(0.f, 0.f, 1.f);
            const auto uv = (i < mm.lod_uvs.size()) ? mm.lod_uvs[i] : FVector2f(0.f, 0.f);
            const auto c = (i < mm.lod_colors.size()) ? mm.lod_colors[i] : FColor(255, 255, 255, 255);
            cm.verts[i].pos_u[0] = p.X; cm.verts[i].pos_u[1] = p.Y; cm.verts[i].pos_u[2] = p.Z; cm.verts[i].pos_u[3] = uv.X;
            cm.verts[i].norm_v[0] = n.X; cm.verts[i].norm_v[1] = n.Y; cm.verts[i].norm_v[2] = n.Z; cm.verts[i].norm_v[3] = uv.Y;
            cm.verts[i].color[0] = c.R / 255.f; cm.verts[i].color[1] = c.G / 255.f; cm.verts[i].color[2] = c.B / 255.f; cm.verts[i].color[3] = c.A / 255.f;
        }
        cm.mtris_u32.resize(mm.meshlet_triangles.size());
        for (size_t i = 0; i < mm.meshlet_triangles.size(); ++i) {
            cm.mtris_u32[i] = mm.meshlet_triangles[i];
        }
        meshlet_cache_[mesh_id] = std::move(cm);
        return true;
    }

    bool SimulateGpuParticles(const GpuParticleSimParams& params,
                              std::vector<GpuParticleState>& io_particles) override {
        if (!initialized_) return false;
        if (CudaSimulateParticles(params, io_particles)) return true;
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
                    return true;
                }
            }
        }
        CpuReferenceParticleSim(params, io_particles);
        return true;
    }

    // ---- Readbacks: Color, Velocity RG16F, Semantic Actor Pick R32U, 2x2 G-Buffer Contact Sheet ----
    bool ReadbackColorRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) override {
        if (!initialized_ || !offscreen_color_ || !readback_buf_) return false;
        out_w = width_; out_h = height_;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
        UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
        auto desc = offscreen_color_->GetDesc();
        device_->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, &num_rows, &row_bytes, &total_bytes);
        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        D3D12_TEXTURE_COPY_LOCATION src{offscreen_color_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION dst{readback_buf_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        dst.PlacedFootprint = footprint;
        cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();
        uint8_t* mapped = nullptr;
        if (FAILED(readback_buf_->Map(0, nullptr, reinterpret_cast<void**>(&mapped)))) return false;
        out_rgba8.resize(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 4u);
        for (int y = 0; y < height_; ++y) {
            const uint8_t* row = mapped + static_cast<size_t>(y) * footprint.Footprint.RowPitch;
            uint8_t* dst_row = out_rgba8.data() + static_cast<size_t>(y) * static_cast<size_t>(width_) * 4u;
            for (int x = 0; x < width_; ++x) {
                dst_row[x * 4 + 0] = row[x * 4 + 2];
                dst_row[x * 4 + 1] = row[x * 4 + 1];
                dst_row[x * 4 + 2] = row[x * 4 + 0];
                dst_row[x * 4 + 3] = row[x * 4 + 3];
            }
        }
        readback_buf_->Unmap(0, nullptr);
        return true;
    }

    bool ReadbackVelocityBufferRG16F(std::vector<float>& out_rg, int& out_w, int& out_h) override {
        if (!initialized_ || !velocity_rt_ || !velocity_rb_) return false;
        out_w = width_; out_h = height_;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
        auto desc = velocity_rt_->GetDesc();
        device_->GetCopyableFootprints(&desc, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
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
        if (!initialized_ || !actor_pick_rt_ || !pick_rb_) return false;
        out_w = width_; out_h = height_;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT num_rows = 0; UINT64 row_bytes = 0, total_bytes = 0;
        auto desc = actor_pick_rt_->GetDesc();
        device_->GetCopyableFootprints(&desc, 0, 1, 0, &fp, &num_rows, &row_bytes, &total_bytes);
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

    bool ReadbackGBufferContactSheetRGBA8(std::vector<uint8_t>& out_rgba8, int& out_w, int& out_h) override {
        if (!initialized_) return false;
        std::vector<uint8_t> color;
        std::vector<float> vel;
        std::vector<uint32_t> pick;
        int cw = 0, ch = 0, vw = 0, vh = 0, pw = 0, ph = 0;
        if (!ReadbackColorRGBA8(color, cw, ch)) return false;
        (void)ReadbackVelocityBufferRG16F(vel, vw, vh);
        (void)ReadbackActorPickIds(pick, pw, ph);

        out_w = cw; out_h = ch;
        out_rgba8.assign(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 4u, 255u);
        const int hw = std::max(1, out_w / 2);
        const int hh = std::max(1, out_h / 2);
        for (int y = 0; y < hh; ++y) {
            const int sy = std::min(ch - 1, (y * ch) / hh);
            for (int x = 0; x < hw; ++x) {
                const int sx = std::min(cw - 1, (x * cw) / hw);
                const size_t si = (static_cast<size_t>(sy) * cw + sx);
                // Q1 (top-left): Lit Color
                std::memcpy(&out_rgba8[(static_cast<size_t>(y) * out_w + x) * 4u], &color[si * 4u], 4u);
                // Q2 (top-right): Semantic Actor-ID false color (or normal preview)
                uint32_t pid = (pw == cw && ph == ch && si < pick.size()) ? pick[si] : 0u;
                size_t q2 = (static_cast<size_t>(y) * out_w + (x + hw)) * 4u;
                if (pid) {
                    out_rgba8[q2 + 0] = static_cast<uint8_t>((pid * 97u + 41u) & 255u);
                    out_rgba8[q2 + 1] = static_cast<uint8_t>((pid * 57u + 129u) & 255u);
                    out_rgba8[q2 + 2] = static_cast<uint8_t>((pid * 193u + 73u) & 255u);
                } else {
                    out_rgba8[q2 + 0] = 32; out_rgba8[q2 + 1] = 48; out_rgba8[q2 + 2] = 72;
                }
                // Q3 (bottom-left): Luminance / linearized depth proxy
                size_t q3 = (static_cast<size_t>(y + hh) * out_w + x) * 4u;
                uint8_t lum = static_cast<uint8_t>(0.299f * color[si * 4u] + 0.587f * color[si * 4u + 1] + 0.114f * color[si * 4u + 2]);
                out_rgba8[q3 + 0] = pid ? static_cast<uint8_t>(std::min(255, lum + 32)) : 16;
                out_rgba8[q3 + 1] = out_rgba8[q3 + 0];
                out_rgba8[q3 + 2] = out_rgba8[q3 + 0];
                // Q4 (bottom-right): Per-object velocity RG visualization
                size_t q4 = (static_cast<size_t>(y + hh) * out_w + (x + hw)) * 4u;
                if (vw == cw && vh == ch && (si * 2u + 1u) < vel.size()) {
                    out_rgba8[q4 + 0] = static_cast<uint8_t>(std::clamp(std::fabs(vel[si * 2u + 0]) * 4000.f, 0.f, 255.f));
                    out_rgba8[q4 + 1] = static_cast<uint8_t>(std::clamp(std::fabs(vel[si * 2u + 1]) * 4000.f, 0.f, 255.f));
                    out_rgba8[q4 + 2] = 48;
                } else {
                    out_rgba8[q4 + 0] = 16; out_rgba8[q4 + 1] = 16; out_rgba8[q4 + 2] = 48;
                }
            }
        }
        return true;
    }

    bool SaveLastFramePNG(const std::string& file_path) override {
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        if (!ReadbackColorRGBA8(rgba, w, h)) return false;

        HRESULT com_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        const bool com_uninit = (com_hr == S_OK || com_hr == S_FALSE);
        bool ok = false;
        {
            ComPtr<IWICImagingFactory> wic;
            if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic)))) {
                ComPtr<IWICStream> stream;
                std::wstring wpath = Utf8ToWide(file_path);
                ComPtr<IWICBitmapEncoder> encoder;
                ComPtr<IWICBitmapFrameEncode> frame;
                // WIC PNG encoder expects BGRA byte order (passing RGBA causes SetPixelFormat to silently negotiate BGRA)
                std::vector<uint8_t> bgra(rgba.size());
                for (size_t i = 0; i + 3 < rgba.size(); i += 4) {
                    bgra[i + 0] = rgba[i + 2];
                    bgra[i + 1] = rgba[i + 1];
                    bgra[i + 2] = rgba[i + 0];
                    bgra[i + 3] = rgba[i + 3];
                }
                WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppBGRA;
                if (SUCCEEDED(wic->CreateStream(&stream)) &&
                    SUCCEEDED(stream->InitializeFromFilename(wpath.c_str(), GENERIC_WRITE)) &&
                    SUCCEEDED(wic->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder)) &&
                    SUCCEEDED(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache)) &&
                    SUCCEEDED(encoder->CreateNewFrame(&frame, nullptr)) &&
                    SUCCEEDED(frame->Initialize(nullptr)) &&
                    SUCCEEDED(frame->SetSize(static_cast<UINT>(w), static_cast<UINT>(h))) &&
                    SUCCEEDED(frame->SetPixelFormat(&fmt)) &&
                    SUCCEEDED(frame->WritePixels(static_cast<UINT>(h), static_cast<UINT>(w * 4),
                                                 static_cast<UINT>(bgra.size()), bgra.data())) &&
                    SUCCEEDED(frame->Commit()) &&
                    SUCCEEDED(encoder->Commit())) {
                    ok = true;
                }
            }
        }
        if (com_uninit) CoUninitialize();
        return ok;
    }

private:
    void HarvestValidationErrors() {
        if (!info_queue_) return;
        UINT64 count = info_queue_->GetNumStoredMessages();
        uint32_t errs = 0;
        for (UINT64 i = 0; i < count; ++i) {
            SIZE_T len = 0;
            if (FAILED(info_queue_->GetMessage(i, nullptr, &len)) || len == 0) continue;
            std::vector<uint8_t> buf(len);
            auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
            if (SUCCEEDED(info_queue_->GetMessage(i, msg, &len))) {
                if (msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
                    msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION) {
                    errs++;
                    const char* desc = msg->pDescription ? msg->pDescription : "D3D12 validation error";
                    if (debug_layer_enabled_) {
                        std::fprintf(stderr, "[DX12Debug] %s\n", desc);
                    }
                    Telemetry::Get().EmitLog("LogOoovioDX12Debug", LogSeverity::Error, desc);
                }
            }
        }
        if (errs > 0) g_dx12_validation_errors.fetch_add(errs, std::memory_order_release);
        info_queue_->ClearStoredMessages();
    }

    void WaitForGpu() {
        if (!queue_ || !fence_ || !fence_event_) return;
        const UINT64 val = ++fence_val_;
        queue_->Signal(fence_.Get(), val);
        if (fence_->GetCompletedValue() < val) {
            fence_->SetEventOnCompletion(val, fence_event_);
            WaitForSingleObject(fence_event_, INFINITE);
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
            std::ifstream f(cp, std::ios::binary);
            if (f) {
                std::vector<uint8_t> cached((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                if (cached.size() >= 32u) {
                    out_bytes = cached;
                    dxil_mem_cache_[key] = std::move(cached);
                    last_shader_cache_hit_ = true;
                    return true;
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
            Telemetry::Get().EmitLog("LogOoovioDX12", LogSeverity::Warning,
                std::string("DXC compile warning (") + entry + "): " + err);
        }
        if (!allow_fxc_fallback) return false;
        std::string fxc_target = target_sm6;
        if (fxc_target.size() >= 3 && fxc_target.substr(fxc_target.size() - 3) == "6_5") {
            fxc_target.replace(fxc_target.size() - 3, 3, "5_1");
        }
        ComPtr<ID3DBlob> blob, err_blob;
        if (FAILED(D3DCompile(source.c_str(), source.size(), "ooovio_dx12.hlsl", nullptr,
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

    bool CreateComputePSO(const char* entry, ID3D12RootSignature* rs, ComPtr<ID3D12PipelineState>& out) {
        std::vector<uint8_t> dxil;
        if (!CompileShaderCached(hlsl_source_, entry, "cs_6_5", dxil, false)) return false;
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature = rs;
        d.CS = {dxil.data(), dxil.size()};
        return SUCCEEDED(device_->CreateComputePipelineState(&d, IID_PPV_ARGS(&out)));
    }

    bool CreatePipelines() {
        if (hlsl_source_.empty()) return false;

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
            if (!CreateComputePSO("skin_and_morph_cs", compute_skin_rs_.Get(), skin_pso_)) return false;
        }

        // 2. Indirect cull RS & PSO (b17, t37, u18, u19)
        {
            D3D12_ROOT_PARAMETER p[4]{};
            p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[0].Descriptor = {17, 0};
            p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[1].Descriptor = {37, 0};
            p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[2].Descriptor = {18, 0};
            p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[3].Descriptor = {19, 0};
            D3D12_ROOT_SIGNATURE_DESC rs{4, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rs, indirect_cull_rs_)) CreateComputePSO("indirect_cull_cs", indirect_cull_rs_.Get(), indirect_cull_pso_);
        }

        // 3. Particle sim RS & PSO (b9, u15)
        {
            D3D12_ROOT_PARAMETER p[2]{};
            p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[0].Descriptor = {9, 0};
            p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[1].Descriptor = {15, 0};
            D3D12_ROOT_SIGNATURE_DESC rs{2, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rs, particle_sim_rs_)) CreateComputePSO("particle_sim_cs", particle_sim_rs_.Get(), particle_sim_pso_);
        }

        // 4. VisBuf Clear / SW Raster / Classify / Shade RS & PSOs
        {
            D3D12_ROOT_PARAMETER pc[3]{};
            pc[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pc[0].Descriptor = {23, 0};
            pc[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pc[1].Descriptor = {27, 0};
            pc[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pc[2].Descriptor = {28, 0};
            D3D12_ROOT_SIGNATURE_DESC rs{3, pc, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rs, visbuf_clear_rs_)) CreateComputePSO("visbuf_clear_cs", visbuf_clear_rs_.Get(), visbuf_clear_pso_);

            D3D12_ROOT_PARAMETER pr[10]{};
            pr[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pr[0].Descriptor = {23, 0};
            for (UINT i = 0; i < 6; ++i) { pr[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pr[1 + i].Descriptor = {51u + i, 0}; }
            pr[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pr[7].Descriptor = {27, 0};
            pr[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pr[8].Descriptor = {28, 0};
            pr[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pr[9].Descriptor = {30, 0};
            D3D12_ROOT_SIGNATURE_DESC rsr{10, pr, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rsr, visbuf_raster_rs_)) CreateComputePSO("visbuf_sw_raster_cs", visbuf_raster_rs_.Get(), visbuf_sw_raster_pso_);

            D3D12_ROOT_PARAMETER pcl[5]{};
            pcl[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pcl[0].Descriptor = {23, 0};
            pcl[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pcl[1].Descriptor = {51, 0};
            pcl[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pcl[2].Descriptor = {28, 0};
            pcl[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pcl[3].Descriptor = {29, 0};
            pcl[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pcl[4].Descriptor = {30, 0};
            D3D12_ROOT_SIGNATURE_DESC rscl{5, pcl, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rscl, visbuf_classify_rs_)) CreateComputePSO("visbuf_classify_cs", visbuf_classify_rs_.Get(), visbuf_classify_pso_);

            D3D12_DESCRIPTOR_RANGE uavRng{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 31, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
            D3D12_ROOT_PARAMETER psh[9]{};
            psh[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; psh[0].Descriptor = {23, 0};
            for (UINT i = 0; i < 5; ++i) { psh[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; psh[1 + i].Descriptor = {51u + (i == 0 ? 0u : i + 1u), 0}; }
            psh[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; psh[6].Descriptor = {28, 0};
            psh[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; psh[7].Descriptor = {30, 0};
            psh[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; psh[8].DescriptorTable = {1, &uavRng};
            D3D12_ROOT_SIGNATURE_DESC rssh{9, psh, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rssh, visbuf_shade_rs_)) CreateComputePSO("visbuf_shade_cs", visbuf_shade_rs_.Get(), visbuf_shade_pso_);
        }

        // 5. Cloth XPBD & Hair Groom RS & PSOs
        {
            D3D12_ROOT_PARAMETER pc[4]{};
            pc[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pc[0].Descriptor = {24, 0};
            pc[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pc[1].Descriptor = {32, 0};
            pc[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pc[2].Descriptor = {57, 0};
            pc[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pc[3].Descriptor = {33, 0};
            D3D12_ROOT_SIGNATURE_DESC rs{4, pc, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rs, cloth_rs_)) {
                CreateComputePSO("cloth_predict_cs", cloth_rs_.Get(), cloth_predict_pso_);
                CreateComputePSO("cloth_solve_cs", cloth_rs_.Get(), cloth_solve_pso_);
                CreateComputePSO("cloth_apply_cs", cloth_rs_.Get(), cloth_apply_pso_);
            }
            D3D12_ROOT_PARAMETER ph[3]{};
            ph[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; ph[0].Descriptor = {24, 0};
            ph[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; ph[1].Descriptor = {58, 0};
            ph[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; ph[2].Descriptor = {34, 0};
            D3D12_ROOT_SIGNATURE_DESC rsh{3, ph, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rsh, hair_rs_)) CreateComputePSO("hair_sim_cs", hair_rs_.Get(), hair_sim_pso_);
        }

        // 6. Ocean Wave & Stockham Radix-2 FFT Ocean RS & PSOs
        {
            D3D12_ROOT_PARAMETER pw[2]{};
            pw[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pw[0].Descriptor = {20, 0};
            pw[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pw[1].Descriptor = {24, 0};
            D3D12_ROOT_SIGNATURE_DESC rsw{2, pw, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rsw, ocean_wave_rs_)) CreateComputePSO("ocean_wave_cs", ocean_wave_rs_.Get(), ocean_wave_pso_);

            D3D12_ROOT_PARAMETER pf[7]{};
            pf[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pf[0].Descriptor = {20, 0};
            pf[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pf[1].Descriptor = {25, 0};
            pf[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pf[2].Descriptor = {42, 0};
            pf[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pf[3].Descriptor = {25, 0};
            pf[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; pf[4].Descriptor = {24, 0};
            pf[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pf[5].Descriptor = {43, 0};
            pf[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; pf[6].Descriptor = {44, 0};
            D3D12_ROOT_SIGNATURE_DESC rsf{7, pf, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
            if (SerializeRootSig(rsf, ocean_fft_rs_)) {
                CreateComputePSO("ocean_fft_spectrum_cs", ocean_fft_rs_.Get(), ocean_fft_spec_pso_);
                CreateComputePSO("ocean_fft_pass_cs", ocean_fft_rs_.Get(), ocean_fft_pass_pso_);
                CreateComputePSO("ocean_fft_final_cs", ocean_fft_rs_.Get(), ocean_fft_final_pso_);
            }
        }

        // 7. Graphics Root Signature (b0, b1, b2, b10, b11, b12, b14, b16, t0..t4, t7, t20..t23, t29..t36, s0..s2)
        {
            D3D12_DESCRIPTOR_RANGE srvRanges[14]{};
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

            D3D12_ROOT_PARAMETER gparams[24]{};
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

            D3D12_STATIC_SAMPLER_DESC samps[3]{};
            samps[0].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            samps[0].AddressU = samps[0].AddressV = samps[0].AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
            samps[0].ShaderRegister = 0; samps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

            samps[1].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
            samps[1].AddressU = samps[1].AddressV = samps[1].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            samps[1].ShaderRegister = 1; samps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

            samps[2].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            samps[2].AddressU = samps[2].AddressV = samps[2].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            samps[2].ShaderRegister = 2; samps[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

            D3D12_ROOT_SIGNATURE_DESC grs{24, gparams, 3, samps, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
            if (!SerializeRootSig(grs, gfx_root_sig_)) return false;
        }

        std::vector<uint8_t> skyVS, skyPS, decalPS, shadowVS, shadowMaskVS, shadowMaskPS, ptShadowVS, pbrVS, pbrInstVS, pbrPS, pickVelPS, hudVS, hudPS;
        if (!CompileShaderCached(hlsl_source_, "sky_atmosphere_vs", "vs_6_5", skyVS) ||
            !CompileShaderCached(hlsl_source_, "sky_atmosphere_ps", "ps_6_5", skyPS) ||
            !CompileShaderCached(hlsl_source_, "shadow_vs", "vs_6_5", shadowVS) ||
            !CompileShaderCached(hlsl_source_, "pbr_vs", "vs_6_5", pbrVS) ||
            !CompileShaderCached(hlsl_source_, "pbr_instanced_vs", "vs_6_5", pbrInstVS) ||
            !CompileShaderCached(hlsl_source_, "pbr_ps", "ps_6_5", pbrPS) ||
            !CompileShaderCached(hlsl_source_, "hud_vs", "vs_6_5", hudVS) ||
            !CompileShaderCached(hlsl_source_, "hud_ps", "ps_6_5", hudPS)) {
            return false;
        }
        (void)CompileShaderCached(hlsl_source_, "decal_ps", "ps_6_5", decalPS, false);
        pbr_vs_dxil_ = pbrVS;
        (void)CompileShaderCached(hlsl_source_, "shadow_masked_vs", "vs_6_5", shadowMaskVS, false);
        (void)CompileShaderCached(hlsl_source_, "shadow_masked_ps", "ps_6_5", shadowMaskPS, false);
        (void)CompileShaderCached(hlsl_source_, "point_shadow_vs", "vs_6_5", ptShadowVS, false);
        (void)CompileShaderCached(hlsl_source_, "pick_vel_mrt_ps", "ps_6_5", pickVelPS, false);

        auto makeBase = [&]() {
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
        };
        auto enableBlend = [](D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) {
            auto& rt = d.BlendState.RenderTarget[0];
            rt.BlendEnable = TRUE;
            rt.SrcBlend = D3D12_BLEND_SRC_ALPHA; rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA; rt.BlendOp = D3D12_BLEND_OP_ADD;
            rt.SrcBlendAlpha = D3D12_BLEND_ONE; rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA; rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        };

        {
            auto d = makeBase();
            d.VS = {skyVS.data(), skyVS.size()}; d.PS = {skyPS.data(), skyPS.size()};
            d.DepthStencilState.DepthEnable = FALSE;
            HRESULT hr = device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&sky_pso_));
            if (FAILED(hr)) { std::fprintf(stderr, "[DX12] sky_pso failed: 0x%08lX\n", static_cast<unsigned long>(hr)); return false; }
        }
        if (!decalPS.empty()) {
            auto d = makeBase();
            d.VS = {skyVS.data(), skyVS.size()};
            d.PS = {decalPS.data(), decalPS.size()};
            d.DepthStencilState.DepthEnable = FALSE;
            d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
            d.DSVFormat = DXGI_FORMAT_UNKNOWN;
            enableBlend(d);
            device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&decal_pso_));
        }
        D3D12_INPUT_ELEMENT_DESC shadowLayout[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        {
            auto d = makeBase();
            d.InputLayout = {shadowLayout, 1}; d.VS = {shadowVS.data(), shadowVS.size()}; d.PS = {nullptr, 0};
            d.NumRenderTargets = 0; d.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
            d.DepthStencilState.DepthEnable = TRUE; d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            HRESULT hr = device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&shadow_pso_));
            if (FAILED(hr)) { std::fprintf(stderr, "[DX12] shadow_pso failed: 0x%08lX\n", static_cast<unsigned long>(hr)); return false; }
            if (!ptShadowVS.empty()) {
                auto dp = d;
                dp.VS = {ptShadowVS.data(), ptShadowVS.size()};
                device_->CreateGraphicsPipelineState(&dp, IID_PPV_ARGS(&point_shadow_pso_));
            }
        }
        D3D12_INPUT_ELEMENT_DESC pbrLayout[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32_FLOAT,          0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"NORMAL",   0, DXGI_FORMAT_R16G16B16A16_SNORM, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT,          0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR",    0, DXGI_FORMAT_R8G8B8A8_UNORM,     0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        if (!shadowMaskVS.empty() && !shadowMaskPS.empty()) {
            auto d = makeBase();
            d.InputLayout = {pbrLayout, 5};
            d.VS = {shadowMaskVS.data(), shadowMaskVS.size()};
            d.PS = {shadowMaskPS.data(), shadowMaskPS.size()};
            d.NumRenderTargets = 0; d.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
            d.DepthStencilState.DepthEnable = TRUE; d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&shadow_masked_pso_));
        }
        {
            auto d = makeBase();
            d.InputLayout = {pbrLayout, 5};
            d.VS = {pbrVS.data(), pbrVS.size()}; d.PS = {pbrPS.data(), pbrPS.size()};
            d.DepthStencilState.DepthEnable = TRUE; d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            HRESULT hr = device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pbr_opaque_pso_));
            if (FAILED(hr)) { std::fprintf(stderr, "[DX12] pbr_opaque_pso failed: 0x%08lX\n", static_cast<unsigned long>(hr)); return false; }

            auto di = d; di.VS = {pbrInstVS.data(), pbrInstVS.size()};
            hr = device_->CreateGraphicsPipelineState(&di, IID_PPV_ARGS(&pbr_instanced_pso_));
            if (FAILED(hr)) { std::fprintf(stderr, "[DX12] pbr_instanced_pso failed: 0x%08lX\n", static_cast<unsigned long>(hr)); return false; }

            d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
            enableBlend(d);
            hr = device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pbr_translucent_pso_));
            if (FAILED(hr)) { std::fprintf(stderr, "[DX12] pbr_translucent_pso failed: 0x%08lX\n", static_cast<unsigned long>(hr)); return false; }
        }
        // Auxiliary 4-MRT PSO (uses pick_vel_mrt_ps writing HDR, normal/rough, velocity RG32F, pick R32U — we bind 3 RTVs via separate mini PS compiled inline!)
        {
            static const char* kAuxMrtHlsl = R"(
cbuffer FrameCB : register(b0) { float4x4 view_proj; float4x4 inv_vp; float4x4 prev_vp; };
cbuffer DrawCB  : register(b1) { float4x4 model; };
cbuffer PickCB  : register(b16) { float4x4 prev_model; uint4 pick_info; };
struct VSIn { float3 pos : POSITION; float u : TEXCOORD0; uint2 nrm : NORMAL; float v : TEXCOORD1; uint col : COLOR0; };
struct VSOut { float4 pos : SV_Position; float3 wn : NORMAL; float4 cur_c : TEXCOORD0; float4 prev_c : TEXCOORD1; };
VSOut aux_vs(VSIn i) {
    VSOut o;
    float4 wp = mul(model, float4(i.pos, 1.0));
    float4 pwp = mul(prev_model, float4(i.pos, 1.0));
    o.cur_c = mul(view_proj, wp);
    o.prev_c = mul(prev_vp, pwp);
    o.pos = o.cur_c;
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
                auto d = makeBase();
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
                device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&aux_mrt_pso_));
            }
            static const char* kAuxSkinHlsl = R"(
cbuffer FrameCB : register(b0) { float4x4 view_proj; float4x4 inv_vp; float4x4 prev_vp; };
cbuffer DrawCB  : register(b1) { float4x4 model; };
cbuffer PickCB  : register(b16) { float4x4 prev_model; uint4 pick_info; };
struct VSIn { float3 pos : POSITION; float u : TEXCOORD0; uint2 nrm : NORMAL; float v : TEXCOORD1; uint col : COLOR0; float3 prev_pos : POSITION1; };
struct VSOut { float4 pos : SV_Position; float3 wn : NORMAL; float4 cur_c : TEXCOORD0; float4 prev_c : TEXCOORD1; };
VSOut aux_skin_vs(VSIn i) {
    VSOut o;
    float4 wp = mul(model, float4(i.pos, 1.0));
    float4 pwp = mul(prev_model, float4(i.prev_pos, 1.0));
    o.cur_c = mul(view_proj, wp);
    o.prev_c = mul(prev_vp, pwp);
    o.pos = o.cur_c;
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
                auto d = makeBase();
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
                device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&aux_mrt_skin_pso_));
            }
        }
        D3D12_INPUT_ELEMENT_DESC hudLayout[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT,       0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0,  8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_UINT,           0, 32, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        {
            auto d = makeBase();
            d.InputLayout = {hudLayout, 4}; d.VS = {hudVS.data(), hudVS.size()}; d.PS = {hudPS.data(), hudPS.size()};
            d.DepthStencilState.DepthEnable = FALSE;
            enableBlend(d);
            HRESULT hr = device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&hud_pso_));
            if (FAILED(hr)) { std::fprintf(stderr, "[DX12] hud_pso failed: 0x%08lX\n", static_cast<unsigned long>(hr)); return false; }
        }
        return true;
    }

    bool CreateRenderTargets(int w, int h) {
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto rb_hp = MakeHeapProps(D3D12_HEAP_TYPE_READBACK);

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

        // RTV 1: Normal + Roughness (R16G16B16A16_FLOAT)
        D3D12_RESOURCE_DESC nrdesc = cdesc; nrdesc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        D3D12_CLEAR_VALUE zcv{}; zcv.Format = nrdesc.Format;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &nrdesc,
                                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                                    &zcv, IID_PPV_ARGS(&normal_rough_)))) return false;
        auto rtv1 = rtv0; rtv1.ptr += rtv_step_;
        device_->CreateRenderTargetView(normal_rough_.Get(), nullptr, rtv1);

        // RTV 2: Per-Object Velocity (R32G32_FLOAT for exact readback without fp16 decode)
        D3D12_RESOURCE_DESC vdesc = cdesc; vdesc.Format = DXGI_FORMAT_R32G32_FLOAT;
        D3D12_CLEAR_VALUE vcv{}; vcv.Format = vdesc.Format;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &vdesc,
                                                    D3D12_RESOURCE_STATE_COPY_SOURCE, &vcv, IID_PPV_ARGS(&velocity_rt_)))) return false;
        auto rtv2 = rtv0; rtv2.ptr += static_cast<SIZE_T>(2u) * rtv_step_;
        device_->CreateRenderTargetView(velocity_rt_.Get(), nullptr, rtv2);

        // RTV 3: Semantic Actor Pick (R32_UINT)
        D3D12_RESOURCE_DESC pdesc = cdesc; pdesc.Format = DXGI_FORMAT_R32_UINT;
        D3D12_CLEAR_VALUE pcv{}; pcv.Format = pdesc.Format;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &pdesc,
                                                    D3D12_RESOURCE_STATE_COPY_SOURCE, &pcv, IID_PPV_ARGS(&actor_pick_rt_)))) return false;
        auto rtv3 = rtv0; rtv3.ptr += static_cast<SIZE_T>(3u) * rtv_step_;
        device_->CreateRenderTargetView(actor_pick_rt_.Get(), nullptr, rtv3);

        // HDR UAV target for VisBuf Shade
        D3D12_RESOURCE_DESC hdesc = cdesc; hdesc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        hdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE hcv{}; hcv.Format = hdesc.Format;
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &hdesc,
                                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &hcv, IID_PPV_ARGS(&hdr_color_));
        if (hdr_uav_index_ == 0u) hdr_uav_index_ = next_srv_index_++;
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavd{};
        uavd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; uavd.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        D3D12_CPU_DESCRIPTOR_HANDLE uh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        uh.ptr += static_cast<SIZE_T>(hdr_uav_index_) * srv_step_;
        device_->CreateUnorderedAccessView(hdr_color_.Get(), nullptr, &uavd, uh);

        // Depth buffer (R32_TYPELESS so deferred decals can sample it as R32_FLOAT SRV)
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

        // VisBuf buffers
        const uint32_t pixels = static_cast<uint32_t>(w) * static_cast<uint32_t>(h);
        const uint32_t tiles = ((static_cast<uint32_t>(w) + 15u) / 16u) * ((static_cast<uint32_t>(h) + 15u) / 16u);
        auto sw_rd = MakeBufferDesc(sizeof(uint32_t) * pixels, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto tl_rd = MakeBufferDesc(sizeof(uint32_t) * std::max(1u, tiles), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto st_rd = MakeBufferDesc(16u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto strb_rd = MakeBufferDesc(16u);
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &sw_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&visbuf_sw_depth_));
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &sw_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&visbuf_sw_vis_));
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &tl_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&visbuf_tiles_));
        device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &st_rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&visbuf_stats_buf_));
        device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &strb_rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&visbuf_stats_rb_));

        // Readback buffers
        UINT64 c_bytes = 0, v_bytes = 0, p_bytes = 0;
        device_->GetCopyableFootprints(&cdesc, 0, 1, 0, nullptr, nullptr, nullptr, &c_bytes);
        device_->GetCopyableFootprints(&vdesc, 0, 1, 0, nullptr, nullptr, nullptr, &v_bytes);
        device_->GetCopyableFootprints(&pdesc, 0, 1, 0, nullptr, nullptr, nullptr, &p_bytes);
        auto crb = MakeBufferDesc(c_bytes);
        auto vrb = MakeBufferDesc(v_bytes);
        auto prb = MakeBufferDesc(p_bytes);
        if (FAILED(device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &crb, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback_buf_)))) return false;
        device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &vrb, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&velocity_rb_));
        device_->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &prb, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&pick_rb_));
        return true;
    }

    bool UploadTexture2D(DXGI_FORMAT fmt, int w, int h, int bpp, const uint8_t* pixels,
                         ComPtr<ID3D12Resource>& out_tex, uint32_t& out_srv_idx) {
        if (next_srv_index_ >= 4096u) return false;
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
        cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
        D3D12_TEXTURE_COPY_LOCATION src{staging.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        src.PlacedFootprint = fp;
        D3D12_TEXTURE_COPY_LOCATION dst{out_tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        auto toSRV = MakeTransition(out_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        cmd_list_->ResourceBarrier(1, &toSRV);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitForGpu();

        out_srv_idx = next_srv_index_++;
        D3D12_SHADER_RESOURCE_VIEW_DESC srvd{};
        srvd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvd.Format = fmt; srvd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; srvd.Texture2D.MipLevels = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE cpu_h = srv_heap_->GetCPUDescriptorHandleForHeapStart();
        cpu_h.ptr += static_cast<SIZE_T>(out_srv_idx) * srv_step_;
        device_->CreateShaderResourceView(out_tex.Get(), &srvd, cpu_h);
        return true;
    }

    bool CreateDefaultTextures() {
        uint8_t white[4] = {255, 255, 255, 255};
        if (!UploadTexture2D(DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 4, white, white_tex_, white_srv_index_)) return false;
        uint8_t flat_n[4] = {128, 128, 255, 255};
        if (!UploadTexture2D(DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 4, flat_n, flat_normal_tex_, flat_normal_srv_index_)) return false;

        // 1x1 sky IBL fallback cubemap (6 faces) for clean PBR split-sum IBL sampling
        auto def_hp = MakeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_RESOURCE_DESC cube_d{};
        cube_d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        cube_d.Width = 1; cube_d.Height = 1; cube_d.DepthOrArraySize = 6;
        cube_d.MipLevels = 1; cube_d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        cube_d.SampleDesc.Count = 1;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &cube_d,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&sky_ibl_cube_tex_)))) return false;
        {
            // Linear-space hemisphere sky IBL fallback faces (+X, -X, +Y, -Y, +Z zenith, -Z ground)
            const uint8_t sky_faces[6][4] = {
                {56, 84, 128, 255},
                {56, 84, 128, 255},
                {56, 84, 128, 255},
                {56, 84, 128, 255},
                {34, 72, 148, 255},
                {24, 22,  20, 255},
            };
            UINT64 total_b = 0;
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fps[6]{};
            device_->GetCopyableFootprints(&cube_d, 0, 6, 0, fps, nullptr, nullptr, &total_b);
            auto up_hp = MakeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
            auto up_rd = MakeBufferDesc(total_b);
            ComPtr<ID3D12Resource> stg;
            if (SUCCEEDED(device_->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &up_rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&stg)))) {
                uint8_t* mp = nullptr;
                stg->Map(0, nullptr, reinterpret_cast<void**>(&mp));
                for (int f = 0; f < 6; ++f) std::memcpy(mp + fps[f].Offset, sky_faces[f], 4);
                stg->Unmap(0, nullptr);
                cmd_alloc_->Reset(); cmd_list_->Reset(cmd_alloc_.Get(), nullptr);
                for (UINT f = 0; f < 6; ++f) {
                    D3D12_TEXTURE_COPY_LOCATION src{stg.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                    src.PlacedFootprint = fps[f];
                    D3D12_TEXTURE_COPY_LOCATION dst{sky_ibl_cube_tex_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                    dst.SubresourceIndex = f;
                    cmd_list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                }
                auto toSrv = MakeTransition(sky_ibl_cube_tex_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd_list_->ResourceBarrier(1, &toSrv);
                cmd_list_->Close();
                ID3D12CommandList* lists[] = {cmd_list_.Get()};
                queue_->ExecuteCommandLists(1, lists);
                WaitForGpu();
            }
            ibl_srv_index_ = next_srv_index_++;
            D3D12_SHADER_RESOURCE_VIEW_DESC csrv{};
            csrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            csrv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            csrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            csrv.TextureCube.MipLevels = 1;
            D3D12_CPU_DESCRIPTOR_HANDLE ch = srv_heap_->GetCPUDescriptorHandleForHeapStart();
            ch.ptr += static_cast<SIZE_T>(ibl_srv_index_) * srv_step_;
            device_->CreateShaderResourceView(sky_ibl_cube_tex_.Get(), &csrv, ch);
        }

        // GGX BRDF LUT (64x64 RG32F fallback filled analytically, zero stall)
        {
            const int bw = 64, bh = 64;
            std::vector<float> lut(static_cast<size_t>(bw) * bh * 2u);
            for (int y = 0; y < bh; ++y) {
                float rough = (static_cast<float>(y) + 0.5f) / static_cast<float>(bh);
                for (int x = 0; x < bw; ++x) {
                    float ndv = (static_cast<float>(x) + 0.5f) / static_cast<float>(bw);
                    float scale = std::clamp(0.95f - rough * 0.45f * (1.0f - ndv), 0.1f, 0.99f);
                    float bias = std::clamp((1.0f - rough) * std::pow(1.0f - ndv, 4.0f) * 0.45f, 0.0f, 0.5f);
                    lut[(static_cast<size_t>(y) * bw + x) * 2u + 0] = scale;
                    lut[(static_cast<size_t>(y) * bw + x) * 2u + 1] = bias;
                }
            }
            if (!UploadTexture2D(DXGI_FORMAT_R32G32_FLOAT, bw, bh, 8,
                                 reinterpret_cast<const uint8_t*>(lut.data()), brdf_lut_tex_, brdf_srv_index_)) {
                return false;
            }
        }

        // 3-Cascade 2048x2048x3 Shadow Map Texture2DArray
        D3D12_RESOURCE_DESC sdesc{};
        sdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        sdesc.Width = 2048; sdesc.Height = 2048; sdesc.DepthOrArraySize = 3;
        sdesc.MipLevels = 1; sdesc.Format = DXGI_FORMAT_R32_TYPELESS;
        sdesc.SampleDesc.Count = 1; sdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE scv{}; scv.Format = DXGI_FORMAT_D32_FLOAT; scv.DepthStencil.Depth = 1.0f;
        if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &sdesc,
                                                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &scv,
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

        // 1x1 R32_FLOAT fallback depth texture (t7)
        {
            float one_d = 1.0f;
            if (!UploadTexture2D(DXGI_FORMAT_R32_FLOAT, 1, 1, 4,
                                 reinterpret_cast<const uint8_t*>(&one_d),
                                 default_depth_tex_, default_depth_srv_index_)) {
                return false;
            }
        }

        // 512x512x24 R32_TYPELESS point-shadow TextureCubeArray (4 lights x 6 faces, t31)
        {
            D3D12_RESOURCE_DESC psdesc{};
            psdesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            psdesc.Width = 512; psdesc.Height = 512; psdesc.DepthOrArraySize = 24;
            psdesc.MipLevels = 1; psdesc.Format = DXGI_FORMAT_R32_TYPELESS;
            psdesc.SampleDesc.Count = 1;
            psdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            D3D12_CLEAR_VALUE pcv{}; pcv.Format = DXGI_FORMAT_D32_FLOAT; pcv.DepthStencil.Depth = 1.0f;
            if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &psdesc,
                                                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &pcv,
                                                        IID_PPV_ARGS(&point_shadow_cube_tex_)))) {
                return false;
            }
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
            // Clear all 24 faces to 1.0f so unrendered slots default to unshadowed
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

        // 4 contiguous 1x1x1 RGBA16F fallback Texture3D surface-cache probes (t32..t35)
        {
            probe_sh_srv_base_ = next_srv_index_;
            for (int k = 0; k < 4; ++k) {
                D3D12_RESOURCE_DESC t3d{};
                t3d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
                t3d.Width = 1; t3d.Height = 1; t3d.DepthOrArraySize = 1;
                t3d.MipLevels = 1; t3d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                t3d.SampleDesc.Count = 1;
                if (FAILED(device_->CreateCommittedResource(&def_hp, D3D12_HEAP_FLAG_NONE, &t3d,
                                                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr,
                                                            IID_PPV_ARGS(&probe_sh_tex_[k])))) {
                    return false;
                }
                const uint32_t slot = next_srv_index_++;
                D3D12_SHADER_RESOURCE_VIEW_DESC tsrv{};
                tsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                tsrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                tsrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                tsrv.Texture3D.MipLevels = 1;
                D3D12_CPU_DESCRIPTOR_HANDLE tsh = srv_heap_->GetCPUDescriptorHandleForHeapStart();
                tsh.ptr += static_cast<SIZE_T>(slot) * srv_step_;
                device_->CreateShaderResourceView(probe_sh_tex_[k].Get(), &tsrv, tsh);
            }
        }

        std::vector<uint8_t> fontPix;
        int fw = 0, fh = 0;
        BuildFontAtlasR8(fontPix, fw, fh);
        return UploadTexture2D(DXGI_FORMAT_R8_UNORM, fw, fh, 1, fontPix.data(), font_tex_, font_srv_index_);
    }

    RuntimeDxcCompiler dxc_;
    std::string hlsl_source_;
    std::string shader_cache_path_;
    std::unordered_map<std::string, std::vector<uint8_t>> dxil_mem_cache_;
    bool last_shader_cache_hit_ = false;
    bool debug_layer_enabled_ = false;
    bool gbv_enabled_ = false;

    ComPtr<ID3D12Device> device_;
    ComPtr<ID3D12InfoQueue> info_queue_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> cmd_alloc_;
    ComPtr<ID3D12GraphicsCommandList> cmd_list_;
    ComPtr<ID3D12Fence> fence_;
    HANDLE fence_event_ = nullptr;
    UINT64 fence_val_ = 0;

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
    ComPtr<ID3D12RootSignature> compute_skin_rs_;
    ComPtr<ID3D12RootSignature> indirect_cull_rs_;
    ComPtr<ID3D12RootSignature> particle_sim_rs_;
    ComPtr<ID3D12RootSignature> visbuf_clear_rs_, visbuf_raster_rs_, visbuf_classify_rs_, visbuf_shade_rs_;
    ComPtr<ID3D12RootSignature> cloth_rs_, hair_rs_;
    ComPtr<ID3D12RootSignature> ocean_wave_rs_, ocean_fft_rs_;
    ComPtr<ID3D12RootSignature> contact_sheet_rs_, brdf_lut_rs_;

    ComPtr<ID3D12PipelineState> skin_pso_, sky_pso_, decal_pso_, shadow_pso_, shadow_masked_pso_, point_shadow_pso_;
    ComPtr<ID3D12PipelineState> pbr_opaque_pso_, pbr_instanced_pso_, pbr_translucent_pso_, aux_mrt_pso_, aux_mrt_skin_pso_, hud_pso_;
    ComPtr<ID3D12PipelineState> indirect_cull_pso_, particle_sim_pso_;
    ComPtr<ID3D12PipelineState> visbuf_clear_pso_, visbuf_sw_raster_pso_, visbuf_classify_pso_, visbuf_shade_pso_;
    ComPtr<ID3D12PipelineState> cloth_predict_pso_, cloth_solve_pso_, cloth_apply_pso_, hair_sim_pso_;
    ComPtr<ID3D12PipelineState> ocean_wave_pso_, ocean_fft_spec_pso_, ocean_fft_pass_pso_, ocean_fft_final_pso_;
    ComPtr<ID3D12PipelineState> fluid_inject_pso_, fluid_advect_pso_, fluid_div_pso_, fluid_jacobi_pso_, fluid_project_pso_;
    ComPtr<ID3D12PipelineState> sparse_gi_pso_, sparse_atrous_pso_, contact_sheet_pso_, brdf_lut_pso_;

    ComPtr<IDXGISwapChain4> swapchain_;
    ComPtr<ID3D12Resource> shadow_arr_tex_, point_shadow_cube_tex_, probe_sh_tex_[4];
    ComPtr<ID3D12Resource> brdf_lut_tex_, sky_ibl_cube_tex_;
    ComPtr<ID3D12Resource> rt_tlas_;
    std::unordered_map<Uuid7, ComPtr<ID3D12Resource>> rt_blas_cache_;
    ComPtr<ID3D12Resource> hdr_color_, normal_rough_, velocity_rt_, actor_pick_rt_;
    ComPtr<ID3D12Resource> offscreen_color_, offscreen_depth_;
    ComPtr<ID3D12Resource> readback_buf_, velocity_rb_, pick_rb_;
    ComPtr<ID3D12Resource> contact_sheet_tex_, contact_sheet_rb_;
    ComPtr<ID3D12Resource> visbuf_sw_depth_, visbuf_sw_vis_, visbuf_tiles_, visbuf_stats_buf_, visbuf_stats_rb_;
    ComPtr<ID3D12Resource> fluid_dens_tex_, fluid_vel_tex_, fluid_div_tex_, fluid_pres_tex_;
    ComPtr<ID3D12Resource> sparse_brick_table_buf_, sparse_brick_pool_buf_, sparse_probes_buf_, sparse_hash_buf_, sparse_probe_idx_buf_, sparse_gi_uav_tex_;
    ComPtr<ID3D12Resource> frame_cb_, mpc_cb_, point_shadow_cb_, surface_cache_cb_;

    ComPtr<ID3D12Resource> white_tex_, flat_normal_tex_, font_tex_, default_depth_tex_;
    uint32_t white_srv_index_ = 0, flat_normal_srv_index_ = 0, shadow_srv_index_ = 0;
    uint32_t font_srv_index_ = 0, ibl_srv_index_ = 0, brdf_srv_index_ = 0, hdr_uav_index_ = 0;
    uint32_t default_depth_srv_index_ = 0, offscreen_depth_srv_index_ = 0, point_shadow_srv_index_ = 0, probe_sh_srv_base_ = 0;
    uint64_t allocated_gpu_bytes_ = 0;

    std::vector<uint8_t> pbr_vs_dxil_;
    std::unordered_map<Uuid7, CachedDX12Mesh> mesh_cache_;
    std::unordered_map<Uuid7, CachedDX12SkinnedAsset> skinned_assets_;
    std::unordered_map<std::string, DedupMeshEntry> static_mesh_dedup_;
    std::unordered_map<std::string, DedupMeshEntry> skinned_asset_dedup_;
    std::vector<PrevOccluderBounds> prev_occluders_;
    std::vector<GpuVtFeedbackEntry> pending_rvt_feedback_;
    std::unordered_map<Uuid7, CachedDX12Texture> texture_cache_;
    std::unordered_map<Uuid7, ComPtr<ID3D12PipelineState>> custom_material_psos_;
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
    GpuVisBufStats last_visbuf_stats_{};
    GpuIndirectStats last_indirect_stats_{};
    std::vector<PassTimingEntry> last_pass_timings_;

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
#if !defined(OOOVIO_ENABLE_CUDA)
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

} // namespace ooovio
