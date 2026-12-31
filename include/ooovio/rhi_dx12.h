#pragma once

#include "ooovio/rhi.h"
#include <cstdint>
#include <memory>
#include <string>

namespace ooovio {

struct DX12DeviceInfo {
    bool available = false;
    int adapter_count = 0;
    std::string adapter_name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint64_t dedicated_video_mem = 0;
    int feature_level_major = 0;
    int feature_level_minor = 0;
    bool raytracing_supported = false;
    bool cuda_interop_supported = false;
};

// Query DirectX 12 hardware adapters (D3D12 Feature Level 12_1+ on Windows; unavailable on macOS/Linux)
DX12DeviceInfo QueryDX12DeviceInfo();

// Create a modern DirectX 12 (D3D12 + HLSL SM 6.x) RHI device (with optional CUDA-DX12 shared memory interop)
std::unique_ptr<IRHIDevice> CreateDX12RHIDevice();

// Path to the HLSL Shader Model 6.x shader suite (src/rhi/dx12/shaders/ooovio_dx12.hlsl)
const char* GetDX12ShaderSourcePath();

// Cross-platform verification that ooovio_dx12.hlsl contains full SM 6.x AAA parity
// entry points (physical sky, 16-tap Poisson CSM, MRA, 3-ring VioGI, SDF GI, Hi-Z pyramid,
// Auto-Exposure, SM 6.5 Amplification/Mesh shaders, Clustered Lights, Volumetric Fog, WPO,
// Layered Substrate/Hair/Refraction, Virtual Texturing, 16K VSM, DXR Multi-Bounce GI,
// SVGF Temporal/A-Trous denoising, GPU Compute Particle Simulation + Billboards,
// Wave 5/6/7/8 VisBuf, Sparse Brick SDF GI, 3D Fluid, FFT Ocean, GPU Cloth/Groom),
// plus structural syntax checks (balanced delimiters, b0 FrameConstants fields, zero MSL leakage).
bool ValidateDX12ShaderParity(std::string* out_report = nullptr);

// Count of D3D12 Debug Layer validation errors recorded during the most recent session
// (0 when OOOVIO_DX12_DEBUG=1 reports no errors or when debug layer is unavailable).
uint32_t GetLastDX12ValidationErrorCount();

// Detailed diagnostics for the most recent DX12 initialization/validation session.
struct DX12ValidationDiagnostics {
    bool debug_layer_active = false;
    bool gbv_active = false;
    bool agility_sdk_factory_active = false;
    uint32_t validation_errors = 0;
    uint32_t validation_warnings = 0;
    uint32_t last_debug_hresult = 0;
};
DX12ValidationDiagnostics GetLastDX12ValidationDiagnostics();

// End-to-end zero-copy DX12 <-> CUDA External Memory (D3D12Resource) & Semaphore (D3D12Fence)
// interop verification: exports shared NT handles from DX12, skins directly into the GPU buffer
// via CUDA, waits on the shared D3D12 fence, and validates bit-accurate vertex output.
bool VerifyDX12CudaExternalInterop(uint32_t vertex_count, float* out_max_err = nullptr);

} // namespace ooovio
