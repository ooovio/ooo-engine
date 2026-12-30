# ooo-engine — Project Handoff & Next-Step Roadmap

This document captures the verified state of **ooo-engine** across both **Apple Silicon (macOS / Metal 3)** and **Windows 11 x64 (Direct3D 12 SM 6.5 / NVIDIA CUDA 13.5 / x86-64 SSE4.1 JIT)**, plus post-Wave 8 cross-platform engineering milestones.

---

## 1. Current Project Snapshot & Verified State

- **Product Name**: `ooo-engine` (C++ namespace `ooovio`, headers `include/ooovio/`, binaries `ooovio` / `ooovio-tests`)
- **Repository**: `https://github.com/ooovio/ooo-engine` (private, default branch `main`, MIT License)
- **Scale**: **440+ tracked files**, **215,000+ LOC** (clean-room C11 / C++20, Objective-C++ for Apple Silicon Metal 3, GLSL for Vulkan 1.3, HLSL SM 6.5 for Direct3D 12, CUDA `.cu` kernels, x86-64 SSE4.1 & ARM64 NEON JIT)
- **Architectural Standards**:
  - UTF-8 strings everywhere, double-precision (`double`) world coordinates, compact cache-line GPU POD structs (`32B GpuVertex`, `64B GpuSkinVertex`, `64B FVioMeshlet`, `32B BVHNode`, `128B FVioGpuSceneInstance`)
  - RFC 9562 time-sorted **UUIDv7** (`src/core/uuid7.c`) for all internal identifiers (no human-name lookups in engine code)
  - Zero third-party trademarked subsystem names, zero hardcoded machine/user paths, zero legacy shims (`include/ue/` stays frozen as the source-compatibility shim surface)

### Verified Status on Apple Silicon (macOS / Apple M2 Ultra)

| Check | Command | Verified Result |
| :--- | :--- | :--- |
| **Native Build (`Makefile`)** | `make -j` | `0` warnings, `0` errors (`-O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter`) |
| **Metal 3 Shader Compilation** | `xcrun -sdk macosx metal -std=metal3.0 -Wall -c ...` | `0` warnings, `0` errors (`src/rhi/metal/shaders/ooovio_metal.metal`) |
| **Vulkan 1.3 GLSL Validation** | `make validate-shaders` | **46 / 46** live `OOOVIO_STAGE_LIVE_*` stages pass `glslangValidator -V --target-env vulkan1.3` |
| **Unit & Integration Test Suite** | `./build/ooovio test` | **305 / 305 passed, 0 failed** (also verified clean with no external sample projects present) |
| **Live MCP Server** | `./build/ooovio mcp --headless` | Exit `0`, **120 live MCP tools**, 8 resources, 2 prompts registered over JSON-RPC 2.0 stdio |
| **Repository Hygiene** | `make check-hygiene` | `0` trademark matches, `0` hardcoded user paths |
| **High-Res Visual Verification** | Wave 8 `1280×720` GPU renders | All 9 Metal 3 & live Vulkan 1.3 showcase renders visually verified clean |

### Verified Status on Windows 11 x64 (NVIDIA GeForce RTX 4070 SUPER / DX12 SM 6.5 / Vulkan 1.3 / CUDA 13.5)

| Check | Command | Verified Result |
| :--- | :--- | :--- |
| **DX12-Only Build & CI Script** | `powershell -ExecutionPolicy Bypass -File .\scripts\build_dx12_win64.ps1 -BuildDir build_dx12 -Config Release` | `0` errors (`ooovio.dll`, `ooovio.exe`, `ooovio-tests.exe`), Agility SDK `1.621.0` (`SDKVersion=621`) bundled, Win64 COFF exports filtered (`68,200 -> 30,673`) |
| **DX12 HLSL SM 6.5 Validation** | `dxc.exe -HV 2021 -O3 -WX` (via `build_dx12_win64.ps1`) | **74 / 74** entry points pass with `0` errors, `0` warnings |
| **DX12-Only Test Suite (w/ Live Vulkan 1.3)** | `.\build_dx12\Release\ooovio.exe test` / `ooovio-tests.exe` | **304 / 304 passed, 0 failed** (exit `0`, `0` Vulkan skips) |
| **DX12 + CUDA 13.5 (`sm_89`) Build** | `cmake --build build_dx12_cuda --config Release -j 16` | `0` errors; Agility SDK `1.621.0` (`D3D12Core.dll` + `d3d12SDKLayers.dll`) bundled; all `.cu` kernels compiled with `ptxas` `0` bytes spill stores/loads |
| **DX12 + CUDA 13.5 + Live Vulkan 1.3 Suite** | `.\build_dx12_cuda\Release\ooovio-tests.exe` | **305 / 305 passed, 0 failed, 0 crashed, 0 skips** (47s, exit `0`) |
| **Vulkan 1.3 GLSL Validation (Win64)** | `third_party\vulkan\bin\glslangValidator.exe -V --target-env vulkan1.3` (`glslang 16.7.0`) | **46 / 46** live `OOOVIO_STAGE_LIVE_*` stages pass with `0` errors |
| **Live NVIDIA Vulkan 1.3 Tests & SSIM** | All 14 live SPIR-V / SSIM / VisBuf / Clustered tests | **14 / 14 passed, 0 skips** (`Wave3_Track3` SSIM `0.9446`, `Wave4_Track2` SSIM `0.9559`, `Wave5_Track8` Pick+Velocity+Ocean parity, `Wave8_Track3` VisBuf & `Wave8_Track4` Clustered Forward+ visually verified) |
| **Win32 Vulkan Swapchain (`VK_KHR_win32_surface`)** | `WindowsNative_Vulkan13Win32SwapchainAndCudaInterop` | `spirv=46 presents=1` via native `HWND` → `VkSurfaceKHR` → `VkSwapchainKHR` |
| **Zero-Copy Vulkan 1.3 ↔ CUDA 13.5 Interop** | `VerifyVulkanCudaExternalInterop(128u)` (`VK_KHR_external_memory_win32` + timeline semaphore) | `vk_cuda_interop_max_err=0.000000` |
| **CUDA `compute-sanitizer` Memcheck** | `compute-sanitizer.bat --tool memcheck` on `WindowsNative_Cuda` & `WindowsNative_Vulkan13Win32SwapchainAndCudaInterop` | **`ERROR SUMMARY: 0 errors`** on both (exit `0`) |
| **CUDA `compute-sanitizer` Racecheck** | `compute-sanitizer.bat --tool racecheck` on `WindowsNative_Cuda` & `WindowsNative_Vulkan13Win32SwapchainAndCudaInterop` | **`0 hazards displayed (0 errors, 0 warnings)`** on both (exit `0`) |
| **Live MCP Server (DX12 Headless)** | `.\build_dx12_cuda\Release\ooovio.exe mcp --headless --width 1280 --height 720` | Exit `0`, `serverInfo.name == "ooo-engine"`, **120** tools registered |
| **Visual Capture Verification** | `render_frame_and_capture`, `render_capture_gbuffer_views`, Wave 3/8 DX12 & Vulkan 1.3 PNGs | Visually verified: accurate RGB/BGRA channel order, cyan deferred decal + Rayleigh/Mie sky on DX12, crisp VisBuf & multicolored clustered point-shadow renders on live NVIDIA Vulkan 1.3 |
| **D3D12 Agility SDK `1.621.0` Debug/GBV** | `OOOVIO_DX12_DEBUG=1` / `OOOVIO_DX12_GBV=1` | Exports (`D3D12SDKVersion=621`, `D3D12SDKPath=".\\D3D12\\"`), DLL bundling (`D3D12Core.dll` + `d3d12SDKLayers.dll`), and `debug=`/`gbv=`/`[DX12Debug]` diagnostics wired; live activation returned `0x887A002D` because OS Optional Feature **"Graphics Tools"** (`C:\Windows\System32\d3d12SDKLayers.dll`) requires an elevated install (`Add-WindowsCapability -Online -Name Tools.Graphics.DirectX~~~~0.0.1.0`) |

*Windows/DX12/Vulkan/CUDA & x86-64 JIT Bring-Up Highlights Completed*:
- Filtered Win64 DLL export table (`scripts/gen_win64_exports.ps1`) keeping all engine/UE/C-ABI symbols well under the 65,535 COFF limit, plus `EKeys` inline linkage and MSVC `DLLEXPORT` (`__declspec(dllexport)`) enabling live out-of-tree Win64 game DLL compilation & hot-reload.
- Live DirectX 12 SM 6.5 RHI (`src/rhi/dx12/rhi_dx12_win32.inl`): 24-param root signature (including `b3` deferred decal CBV), deferred decal projection pass (`R32_TYPELESS`/`R32_FLOAT` depth SRV with DSV unbound during sampling), physical Rayleigh/Mie `sky_atmosphere_ps`, per-quad HUD texture binding (`is_text == 3`), velocity sign parity (`prev_ndc - cur_ndc`), 8-wave Gerstner + Jacobian foam `ocean_wave_cs`, WIC RGBA→BGRA PNG channel fix, compressed texture byte accounting, masked alpha-cutout CSM shadows, real 512×512×24 omnidirectional point-shadow cubemap array, 3D surface-cache GI probe uploads, live `b14` MPC uniforms & `t20..t23` multi-texture custom material PSOs (`CompileMaterialGraphFullPbrHlsl`), BLAKE3 buffer deduplication & 16-bit index packing, per-bone skinned velocity MRT (`aux_mrt_skin_pso_`), frustum + two-phase Hi-Z occlusion stats, RVT feedback, linear hemisphere sky IBL fallback, and exact `EvalCurlTurbulence3D` parity with CPU/CUDA.
- Live Windows Vulkan 1.3 RHI (`src/rhi/vulkan/rhi_vulkan.cpp`): `CreateProcessA` silent `glslangValidator.exe` compilation (`CREATE_NO_WINDOW`), fixed `VioVkPipelineColorBlendStateCreateInfo::attachmentCount` default (`1 -> 0`) for depth-only `nvoglv64.dll` pipeline creation, **`VK_KHR_win32_surface`** windowed swapchain (`HWND` → `VkSurfaceKHR` → `VkSwapchainKHR`), and **zero-copy Vulkan 1.3 ↔ CUDA 13.5 external memory + timeline semaphore interop** (`VK_KHR_external_memory_win32` + `VK_KHR_external_semaphore_win32`).
- Real NVIDIA CUDA 13.5 (`sm_89`) GPU kernels (`skinning_morph.cu`, `meshlet_cull.cu`, `bvh_query.cu`, `mesh_normals.cu`) including `sdf_gi_probe_trace_cuda_kernel_ex` with dynamic point lights, zero-copy DX12↔CUDA interop (`VerifyDX12CudaExternalInterop`), and zero-copy Vulkan↔CUDA interop (`VerifyVulkanCudaExternalInterop`).
- DirectX 12 Agility SDK `1.621.0` integration (`CMakeLists.txt`, `src/tools/ooovio_cli.cpp`, `tests/test_core.cpp`, `debug=`/`gbv=` logging) via `vcpkg` (`directx12-agility:x64-windows@1.621.0`).
- Fixed x86-64 SSE4.1 JIT (`src/engine/vio_script_x64_jit.cpp`) `RFLAGS` clobber bug before `setcc` and ported vector-batch test execution to x86-64.
- Product rename completed (`ooo-engine`) and all sample-project trademark references removed (`OOOVIO_SAMPLE_UPROJECT` / `OOOVIO_SAMPLE_PROJECT_DIR`).

### Completed Development Waves (Waves 1–8)

1. **Core Runtime, Assets & `.uproject` Compatibility**:
   - `UObject` / `FName` / `FProperty` reflection, GC, lock-free job system, multi-version `.uasset`/`.umap`/OFPA/Zen IoStore/v11 `.pak` loaders, `VioLZ` compression, `.glb`/`.gltf`/`.obj`/`.wav`/AVFoundation media, OpenUSD (`UsdSkel`, layer composition, `.usdc` binary Crate round-trip).
   - Verified compatibility across real projects: **ActionRoguelike** (C++ UHT build + live gameplay loop), **Cropout** (stylized island + village + UI + gameplay), and optional external sample projects via `OOOVIO_SAMPLE_UPROJECT`.
2. **Hybrid AAA Rendering & Wave 8 Visual Architecture (Metal 3 + Live Vulkan 1.3)**:
   - **Zero-Stutter Uber-Material `VioVisBuf`**: 16×16 tile classification, 32-slot bindless textures, 9-tap CSM shadows, clustered lights, 128-tri SW micro-triangle rasterizer + HW+SW depth resolve on both Metal 3 and live Vulkan 1.3.
   - **Spatial-Hashed Sparse Brick SDF GI**: O(1) 2048-bucket GPU probe hash, C1 cubic falloff, soft SDF penumbra, 5×5 À-Trous bilateral denoiser.
   - **Persistent GPU-Resident Scene SoA (`FVioGpuScene`)**: 100k+ instances with dirty-bit range coalescing.
   - **Lighting & Post-Processing**: 3-cascade `2048×2048×3` PCF CSM, 4-slot local spot shadows, 24-face omnidirectional cubemap point shadows, 1,024 Clustered Forward+ lights, Pure-GPU 3D Fluid & Stockham FFT Ocean, HWRT BLAS/TLAS + ReSTIR + SVGF, VSM, RVT, Half-Res GTAO, Dual-Kawase Bloom, `VioTAA` / `MetalFX` / Vulkan TAAU.
3. **ARM64 NEON JIT & Procedural Systems**:
   - Native ARM64 + NEON SIMD JIT compiler (`src/engine/vio_script_arm64_jit.cpp`) with sub-millisecond hot-reload cache (`FVioArm64JitHotCache`) and ~7× verified speedup on `UVioPCGGraph` batch nodes (`PcgHashNoiseBatch`, `PcgDensityFilterAndTransformBatch`).
   - Watertight `48×48` procedural island mesh welding (`src/engine/vio_dynamic_mesh.cpp`), Streaming Data Layers & HLOD proxies, `UVioAssetManager`, `UVioGameFeatureSubsystem`.
4. **Physics, Animation, AI, Audio, UI & Netcode**:
   - 32B binned-SAH BVH, 3D GJK+EPA, swept CCD, 6-type joints, Featherstone ABA, XPBD soft bodies, **live GPU XPBD cloth & GPU groom hair** integrated into `Renderer::RenderWorld` (`r.Physics.GpuClothHair`), 3D Voronoi destruction, buoyancy, Pacejka vehicles.
   - Native ACL multi-segment decoder, BlendSpaces, State Machines, AnimMontages, Inertializer, 27-channel `UVioMotionMatcher`, Orientation/Stride Warping, Predictive Foot-Lock, Full-Body IK (FBIK), IK Retargeter.
   - BVH-baked A* NavMesh, Behavior Trees, EQS, Perception, StateTree, Smart Objects, ORCA/RVO crowd avoidance, `FVioMassEntityManager` (100k+ entities).
   - 48 kHz CoreAudio DSP (Hadamard FDN reverb, EQ, compressor, submix graph, BVH occlusion, polyphonic synth), TrueType SDF typography & retained `VioUI`.
   - Deterministic rollback netcode (`FVioDeterministicRollbackManager`) with BLAKE3 world-state checksums, lag-compensated hitscan rewind, spatial interest grid, BLAKE3-CTR authenticated cipher, and `.vioreplay` persistence.
5. **Native AI-Agent MCP Server (`src/tools/mcp_server.cpp`)**:
   - Replaces a legacy GUI editor with **120 live engine tools**, including `scene_analyze_composition_and_lighting`, `qa_run_autonomous_playtest_swarm`, GPU Scene SoA inspector, JIT benchmarking, rollback determinism tests, and uber-material visibility buffer controls.

---

## 2. CI, Release Packaging & Issue Tracking

GitHub Actions CI (`.github/workflows/ci.yml`) runs across `macos-15`, `ubuntu-24.04`, and `windows-2022` and builds/smoke-tests standalone release archives (`ooo-engine-macos-arm64.tar.gz`, `ooo-engine-linux-x64.tar.gz`, `ooo-engine-windows-x64.zip`). Pushing a `v*` tag triggers the `publish-release` job to attach all 3 archives plus `SHA256SUMS.txt` to a GitHub Release.

Cross-platform CI fixes applied (resolving prior runs `52788110445` / `52792077637`):
- Added `#include <cstring>` to `src/rhi/material_compiler.cpp`, resolved `libooovio` relative to executable directory in `src/tools/ooovio_build.cpp`, and fixed all 5 MSVC issues (standard C++20 `<bit>`, UTF-8 path conversions, `rhi_dx12.cpp`, `mcp_server.cpp` string chunking, `window_win32.cpp`).
- Annotated SSE4.1 intrinsics in `src/engine/vio_script_x64_jit.cpp` with CPUID + `__attribute__((target("sse4.1")))` for baseline x86-64 Linux Clang builds and guarded x86-only helpers on ARM64.
- Detected `Apple Paravirtual device` VM GPUs in `src/rhi/metal/rhi_metal.mm` so `macos-15` CI skips hardware Metal 3 tests cleanly instead of aborting inside `IOGPUMetalResource` (override with `OOOVIO_ALLOW_PARAVIRTUAL_METAL=1`).
- Made `GetDX12ShaderSourcePath()` / `GetVulkanShaderSourcePath()` relocatable for standalone release packages, and gated GPU-only tests on GPU-less CI runners (`OOOVIO_REQUIRE_GPU=1` enforces zero skips on hardware).
- Open roadmap items and platform follow-ups are now tracked in GitHub Issues (`.github/ISSUE_TEMPLATE/`).

For historical context from initial bring-up run **`52788110445`** (baseline commit `d0d6687`):

### A. Linux x64 (`ubuntu-24.04` / Clang + CMake) — 1 Fix

- **Already Passed on CI**: `make check-hygiene` passed; **46 / 46** live Vulkan 1.3 GLSL stages passed `glslangValidator`.
- **Failure**:
  1. `src/rhi/material_compiler.cpp` (lines 188, 240): missing `#include <cstring>` for `std::strlen`.
     - **Fix**: Add `#include <cstring>` at the top of `src/rhi/material_compiler.cpp`.

### B. macOS Apple Silicon (`macos-15` / CMake) — 1 Fix

- **Already Passed on CI**: Full CMake build succeeded, Metal 3 `-std=metal3.0 -Wall` shader validation passed, **304 / 305** unit tests passed under CMake.
- **Failure**:
  1. `build_skips_editor_modules` (`tests/test_action_roguelike_compat.cpp:332-333`): when running `./build_cmake/ooovio-tests` before `make` has populated `build/`, `ooovio_build` looked specifically for `build/libooovio.dylib` instead of probing the running executable's directory (or `build_cmake/libooovio.dylib`).
     - **Fix**: In `src/tools/ooovio_build.cpp`, resolve `libooovio.{dylib,so,dll}` by checking the directory of the current executable / `OOOVIO_LIB_DIR` first, then `build/` and `build_cmake/`.

### C. Windows x64 (`windows-2022` / MSVC + CMake) — 5 Fixes

Nearly all 90 C++ source files compiled on MSVC on the very first CI run. Exactly **5 MSVC / Win32 items** remain:

1. **Replace GCC/Clang bit intrinsics with standard C++20 `<bit>` (and portable 64-bit byte-swap)**:
   - Replace `__builtin_clz`, `__builtin_ctz`, `__builtin_ctzll`, `__builtin_popcount` with `std::countl_zero`, `std::countr_zero`, `std::popcount` (`#include <bit>`), and replace `__builtin_bswap64` with `_byteswap_uint64` on `_MSC_VER` (or `std::byteswap` if C++23 / inline portable helper).
   - Affected locations:
     - `src/assets/vio_lz.cpp` (lines 64–66, 517)
     - `src/net/vio_net_replay.cpp` (lines 89, 246, 292)
     - `src/rhi/vio_vsm.cpp` (line 291)
     - `src/rhi/vio_gpu_scene.cpp` (audit for `__builtin_ctzll` / bit-scan intrinsics)
     - `src/rhi/vulkan/rhi_vulkan.cpp` (line 2466)
2. **Windows `std::filesystem::path::c_str()` returns `const wchar_t*`**:
   - Convert with `.string().c_str()` (or `.u8string()` / UTF-8 helper) wherever passed to `const char*` / `std::string` / `printf` APIs.
   - Affected locations:
     - `src/engine/engine_host.cpp` (lines 190, 230)
     - `src/tools/ooovio_build.cpp` (lines 214, 366)
3. **Direct3D 12 backend compile fixes in `src/rhi/dx12/rhi_dx12.cpp`**:
   - Remove duplicate `LastPassTimings()` declaration at line 1554 (already declared at line 957).
   - Fix `D3D12_FEATURE_DATA_D3D12_OPTIONS5` expression syntax typo at line 1400.
   - Fix `CachedDX12Texture` width/height field names (`w` / `h`) at line 1565.
4. **MSVC `C2026: string too big` (>16 KB single string literal) in `src/tools/mcp_server.cpp`**:
   - Lines 6980 and 7026 contain the large 120-tool JSON schema in single string literals exceeding MSVC's 16,380-byte literal cap.
   - **Fix**: Split the schema into smaller chunks appended to a `std::string` (or an array of `std::string_view` chunks joined once in `BuildToolsListJson()`).
5. **Win32 window wrapper fixes in `src/rhi/dx12/window_win32.cpp`**:
   - Line 89 (`C2248`): `PlatformWindow::Impl` private access from the static `WndProc` callback — grant friendship or expose a static dispatch helper on `PlatformWindow`.
   - Line 189 (`C2664`): `LoadCursorW(nullptr, IDC_ARROW)` Unicode mismatch — use `LoadCursorW(nullptr, MAKEINTRESOURCEW(32512))` or ensure `IDC_ARROW` is cast cleanly to `LPCWSTR` under Unicode.

---

## 3. Windows / Direct3D 12 Hardware Bring-Up & Wave 7/8 Parity Roadmap

### Current DX12 Inventory in Repo

- `src/rhi/dx12/rhi_dx12.cpp` (~105 KB): `DX12RHIDevice`, D3D12 command queues/lists, descriptor heaps, PBR MRT pass, CSM, local spot shadow slots, point shadow metadata, DXR BLAS build/refit, indirect draw, meshlet buffers, global SDF / surface cache probes, readback & PNG export.
- `src/rhi/dx12/window_win32.cpp` (~8.6 KB): Native Win32 window + DXGI swapchain + keyboard/mouse input dispatch.
- `src/rhi/dx12/shaders/ooovio_dx12.hlsl` (~116 KB): 26 Shader Model 6.5 entry points.
- `scripts/build_dx12_win64.ps1`: End-to-end Windows build, `dxc.exe` SM 6.5 shader validation, and test execution script.

### Step-by-Step Windows Hardware Bring-Up Checklist

1. **Clean MSVC Build & `dxc.exe` SM 6.5 Validation**:
   - After applying the 5 MSVC fixes in Section 2C, run on a Windows 11 x64 machine (Visual Studio 2022 + Windows 11 SDK + `dxc.exe`):
     ```powershell
     pwsh ./scripts/build_dx12_win64.ps1
     ```
   - Verify all 26+ HLSL SM 6.5 entry points compile cleanly via `cmake --build build_dx12 --target validate_hlsl_shaders` with `-WX` (warnings as errors).
   - Run the full unit test suite (`.\build_dx12\Release\ooovio-tests.exe`) and verify `305 / 305` pass on Windows.
2. **Live Hardware D3D12 Debug Layer & Visual Verification**:
   - Enable the D3D12 Debug Layer + GPU-Based Validation (`ID3D12Debug1`) on a real DX12 Ultimate GPU (NVIDIA RTX 30/40/50 series or AMD RDNA2/3/4) and confirm **0 validation errors, 0 resource-state transition hazards, 0 descriptor leaks**.
   - Run windowed interactive playback (`ooovio.exe run <Project>.uproject --width 1280 --height 720`) and headless MCP (`ooovio.exe mcp --headless --width 1280 --height 720`) on ActionRoguelike, Cropout, and optional external projects.
   - Capture `1280×720` PNG frames from `DX12RHIDevice` and compare pixel/SSIM parity against the Metal 3 and Vulkan 1.3 baselines.
3. **Wave 7 & Wave 8 Feature Parity in `rhi_dx12.cpp` + `ooovio_dx12.hlsl`**:
   Port the Wave 7/8 Metal 3 and Vulkan 1.3 rendering passes into `DX12RHIDevice` so all three desktop graphics backends share identical visual quality:
   - **Uber-Material `VioVisBuf`**: 16×16 tile classification compute pass, 32-slot bindless SRV table (`ResourceDescriptorHeap` SM 6.6 or bounded descriptor table SM 6.5), 128-tri SW micro-triangle rasterizer, HW+SW depth resolve, and 9-tap CSM + clustered lighting in the VisBuf resolve pass.
   - **Spatial-Hashed Sparse Brick SDF GI**: O(1) 2048-bucket GPU probe hash table, C1 cubic probe falloff, soft SDF shadow penumbra, and 5×5 À-Trous edge-stopping bilateral denoiser.
   - **Pure-GPU 3D Fluid & Stockham FFT Ocean**: Advect / divergence / Jacobi pressure projection / gradient subtract compute passes + Stockham FFT ocean displacement & foam normals.
   - **Live GPU XPBD Cloth & GPU Groom Hair**: Connect `r.Physics.GpuClothHair` compute stepping directly inside `DX12RHIDevice` frame submission (matching `Renderer::RenderWorld`).
   - **Clustered Forward+ Lights & Omnidirectional Point Shadows**: Full 1,024-light 3D frustum cluster culling + live 24-face (4 × 6-face) cubemap shadow rendering.
   - **Persistent `FVioGpuScene` SoA Buffer Streaming**: Coalesced dirty-range upload heap ring buffer for 100k+ GPU instances.
   - **DXR 1.1 Inline Ray Tracing & TLAS/BLAS**: Verify hardware ray-traced reflections/shadows/ReSTIR on RTX/RDNA2+ hardware (`D3D12_RAYTRACING_TIER_1_1`).
4. **Windows Platform Native Subsystems**:
   - **WASAPI Audio Backend**: Implement native low-latency 48 kHz WASAPI shared/exclusive output in `src/audio/` (mirroring the macOS CoreAudio AudioUnit backend in `src/audio/audio_engine.cpp`).
   - **Windows Media Foundation Video Decoder**: Implement native MP4/H.264/HEVC hardware-accelerated decoding in `src/engine/` (mirroring `src/engine/media_apple.mm` AVFoundation).
   - **Windows Gamepad / XInput & Raw Input**: Wire `XInput` / `Windows.Gaming.Input` into `window_win32.cpp` (mirroring Apple `GameController` support).
   - **Windows Dynamic Hot-Reload**: Verify `.dll` hot-reload (`LoadLibraryW` / PDB copy-before-load lock avoidance) in `src/tools/hot_reload.cpp` and `src/tools/ooovio_build.cpp`.

---

## 4. NVIDIA CUDA Hardware Bring-Up & Optimization Roadmap

### Current CUDA Inventory in Repo

- `include/ooovio/rhi_cuda.h`: Public CUDA compute & interop API (`CudaImportExternalMemory`, `CudaImportExternalSemaphore`, `CudaDispatchInteropSkinAndSignal`, `CudaStepXpbdCloth`, `CudaRefitBvh`, `CudaSvgfAtrousDenoise`, `CudaTraceSdfGIProbes`, `CudaVsmMarkPages`, `CudaSimulateParticles`, `CudaBakeSurfaceCacheProbes`).
- `src/rhi/cuda/rhi_cuda.cpp` (~89 KB): `CudaRHIDevice`, CPU fallback path when built without `-DOOOVIO_ENABLE_CUDA=1`, and CUDA Runtime/Driver dispatch path when compiled with `nvcc`.
- `src/rhi/cuda/kernels/`:
  - `skinning_morph.cu` — GPU dual-quaternion / linear blend skinning + morph target blending
  - `meshlet_cull.cu` (~49 KB) — Hi-Z + frustum + backface cone meshlet culling, VSM page marking, SDF GI probe tracing, surface cache probe baking, XPBD cloth, particle simulation, SVGF À-Trous denoising
  - `bvh_query.cu` — GPU 32B binned-SAH BVH traversal, raycasts, and LBVH refit
  - `mesh_normals.cu` — Fast tangent/normal recomputation after deformation
- `scripts/build_cuda_linux.sh`: Automated Linux CUDA configure, build, and test script.

### Step-by-Step CUDA Hardware Bring-Up Checklist

1. **Real `nvcc` Compilation (Linux & Windows)**:
   - On an NVIDIA RTX host with CUDA Toolkit 12.x+:
     - **Linux**: `./scripts/build_cuda_linux.sh` (or `cmake -B build_cuda -DOOOVIO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;89;90"`).
     - **Windows**: `cmake -B build_dx12_cuda -G "Visual Studio 17 2022" -A x64 -DOOOVIO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;89;90"`.
   - Audit every `.cu` kernel with `--ptxas-options=-v` to confirm clean compilation, 0 warnings, optimal register counts, and high SM occupancy across Ada (`sm_89`), Ampere (`sm_86`), and Hopper/Blackwell (`sm_90`/`sm_100`).
2. **Live Hardware Kernel Verification**:
   - Run all CUDA-targeted unit tests with `-DOOOVIO_ENABLE_CUDA=ON` under `compute-sanitizer --tool memcheck` and `--tool racecheck` to guarantee **0 illegal memory accesses, 0 shared-memory bank/race hazards, and 0 stream sync bugs**.
   - Verify bit-exact or `< 1e-4` numerical parity between the real GPU `.cu` kernels and the CPU reference implementations for:
     - `skinning_morph.cu`
     - `meshlet_cull.cu` (culling, VSM page marking, SDF GI probes, XPBD cloth, SVGF denoiser)
     - `bvh_query.cu` (ray hits + BVH refit)
     - `mesh_normals.cu`
3. **Zero-Copy Graphics ↔ CUDA External Memory & Semaphore Interop**:
   - **Windows (DX12 ↔ CUDA)**: Validate `ID3D12Device::CreateSharedHandle` → `cudaImportExternalMemory` (`cudaExternalMemoryHandleTypeD3D12Resource`) and `ID3D12Fence` → `cudaImportExternalSemaphore` (`cudaExternalSemaphoreHandleTypeD3D12Fence`) in `CudaDispatchInteropSkinAndSignal`, confirming zero CPU readbacks when skinning/cloth/particles feed directly into DX12 vertex/AS buffers.
   - **Linux & Windows (Vulkan 1.3 ↔ CUDA)**: Validate `VK_KHR_external_memory_fd` / `VK_KHR_external_memory_win32` + `VK_KHR_external_semaphore_*` timeline semaphores between `VulkanRHIDevice` and `CudaRHIDevice`.
4. **RTX Performance Benchmarking & Optional Upgrades**:
   - Profile end-to-end frame time at `1920×1080` and `3840×2160` with NVIDIA Nsight Systems & Nsight Compute (`nsys` / `ncu`).
   - Add CUDA Graphs (`cudaGraphExec_t`) capture for recurring per-frame simulation chains (skinning → normals → BVH refit → XPBD cloth → GI probe update) to eliminate kernel launch overhead.
   - Evaluate optional **NVIDIA DLSS / Streamline** or **FSR 3** upscaler hook alongside `VioTAA` / `MetalFX` / Vulkan TAAU behind the existing upscaler RHI interface.

---

## 5. Post-Wave 8 Cross-Platform Engineering Roadmap

Beyond Windows/DX12 and CUDA bring-up, the highest-leverage next milestones for `ooo-engine` are:

1. **x86-64 AVX2 / AVX-512 Native Script & PCG JIT (`src/engine/vio_script_x64_jit.cpp`)**:
   - Mirror the verified ARM64 NEON JIT (`src/engine/vio_script_arm64_jit.cpp`) on x86-64 (Windows + Linux) using System V AMD64 / Microsoft x64 calling conventions and `VirtualAlloc`/`mprotect` W^X JIT pages, targeting the same ~7×+ PCG batch speedup on Intel/AMD CPUs.
2. **Linux Interactive Desktop Support**:
   - Add a native Wayland / X11 windowing layer (`src/rhi/vulkan/window_linux.cpp`) for `VulkanRHIDevice` swapchain presentation, keyboard/mouse/gamepad input, and PulseAudio/PipeWire 48 kHz audio output.
   - Validate `VulkanRHIDevice` on native Linux Vulkan 1.3 drivers (NVIDIA proprietary, AMD RADV, Intel ANV) without MoltenVK.
3. **Real-Game Polish & Multi-Backend Visual Parity**:
   - Upgrade Cropout procedural world-space resource/building scatter placement so trees, stone, and bushes distribute cleanly across island elevation bands on all 3 GPU backends (Metal 3, Vulkan 1.3, DX12).
   - Run automated `qa_run_autonomous_playtest_swarm` MCP sessions across Metal 3, Vulkan 1.3, and Direct3D 12 and diff `scene_analyze_composition_and_lighting` metrics automatically in CI.
4. **Cross-OS Deterministic Rollback Netcode Stress Testing**:
   - Run multi-process macOS ARM64 ↔ Linux x64 ↔ Windows x64 UDP rollback sessions verifying bit-identical BLAKE3 world-state checksums across architectures (enforcing deterministic FP32 math / `-ffp-contract=off` in physics & gameplay ticks).
5. **Automated Visual Regression & Performance Telemetry**:
   - Track frame times, GPU pass timings (`LastPassTimings()`), memory footprints, and SSIM visual diffs on every PR via MCP headless captures.

---

## 6. Quick-Start Commands & Environment Variables

### Local Build & Verification

```sh
# macOS / Linux fast Makefile build + full verification
make -j
make validate-shaders
make check-hygiene
./build/ooovio test

# macOS local Vulkan 1.3 (MoltenVK + glslangValidator) bootstrap
./scripts/setup_vulkan_macos.sh

# Cross-platform CMake build
cmake -B build_cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build_cmake -j
./build_cmake/ooovio-tests

# Headless MCP server smoke test (120 tools)
./build/ooovio mcp --headless --width 1280 --height 720
```

### Windows & CUDA Build Scripts

```powershell
# Windows x64 Direct3D 12 + HLSL SM 6.5 validation
pwsh ./scripts/build_dx12_win64.ps1
```

```sh
# Linux x86_64 / aarch64 NVIDIA CUDA build
./scripts/build_cuda_linux.sh
```

### Portable Test Environment Variables

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `OOOVIO_TEST_ARTIFACT_DIR` | Output directory for visual test PNG captures | `<temp_dir>/ooovio-test-artifacts` |
| `OOOVIO_ACTIONROGUELIKE_DIR` | Optional ActionRoguelike sample project root | `$HOME/ActionRoguelike` (skipped if absent) |
| `OOOVIO_SAMPLE_UPROJECT` | Optional external sample `.uproject` path | Unset (skipped if absent) |
| `OOOVIO_SAMPLE_PROJECT_DIR` | Optional external sample project root directory | Unset (skipped if absent) |
| `OOOVIO_CROPOUT_DIR` | Optional Cropout sample project root | `$HOME/CropoutSampleProject53` or `/tmp/CropoutSampleProject53` (skipped if absent) |
