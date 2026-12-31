# ooo-engine Platform & Compatibility Matrix

This document provides an evidence-backed record of what `ooo-engine` compiles, tests in headless/CPU mode, executes on real GPU hardware, visually validates, and benchmarks across supported platforms. All claims distinguish **compile-only / shader-validated**, **CPU fallback / headless**, **real-device GPU runtime**, **visual correctness**, **performance**, and **source vs. asset vs. binary/ABI compatibility**.

---

## 1. Evidence Tiers Legend

| Tier | Meaning |
| :--- | :--- |
| **Compile-Only / Shader-Validated** | C11/C++20 library, CLI, tests, and/or offline shader compiler (`xcrun metal`, `glslangValidator`, `dxc`) pass without device execution. |
| **CPU Fallback / Headless** | Core runtime, asset loaders, physics, AI, networking, simulation, and headless 120-tool MCP server (`ooo mcp`) pass on CPU-only or paravirtual CI runners; GPU-only tests report explicit `SKIP` with `skip_reason`. |
| **Real-Device GPU Runtime** | Offscreen/windowed RHI rendering, compute pipelines, and readback pass live on physical GPU hardware (not paravirtual/software-only). |
| **Visual Correctness** | Rendered frames validated via deterministic SSIM / luminance / composition / QA parity checks against reference captures. |
| **Performance Benchmarked** | Uncapped offscreen timing, memory, and cook/startup telemetry recorded under disclosed hardware and command-line conditions. |

---

## 2. OS & GPU Backend Verification Matrix

| Platform / Arch | Backend | Build & Shader Validation | CPU Fallback / Headless CI | Real-Device GPU Runtime | Visual Correctness | Performance | Tracking / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **macOS 13+ (ARM64, Bare-Metal Apple Silicon)** | **Metal 3** | Apple Clang (`C11`/`C++20`); offline `xcrun metal -std=metal3.0 -Wall` (when `MetalToolchain` installed) + runtime `MTLDevice` compilation | Verified | **Verified** on bare-metal Apple Silicon (`M2 Ultra`); opt-in self-hosted CI workflow in `.github/workflows/macos-metal3-baremetal.yml` | **Verified** (`1280x720` Metal 3 MCP composition & QA swarm tests) | Profiled in frame/pass telemetry | See [docs/MACOS_METAL3_CI.md](MACOS_METAL3_CI.md) & `#12` |
| **macOS 15 (ARM64, GitHub-Hosted Paravirtual VM)** | **Metal 3 (Guarded)** | Apple Clang CMake Release (`ooo-engine CI`) | **Verified** (GPU hardware tests emit explicit `SKIP`) | **Unsupported on VM GPU** (`Apple Paravirtual device` lacks bare-metal Metal 3) | N/A (VM GPU skipped) | N/A | Guarded in `src/rhi/metal/rhi_metal.mm`; explicit `SKIP` policy in `#12` |
| **macOS (ARM64, Optional Local)** | **Vulkan 1.3 (MoltenVK)** | `glslangValidator -V --target-env vulkan1.3` (46/46 stages) | Optional local (`./scripts/setup_vulkan_macos.sh`) | Local MoltenVK bring-up only (not default macOS CI lane) | Partial (unit tests) | Not benchmarked | Native Metal 3 is primary on macOS |
| **Linux (`ubuntu-24.04` x64)** | **Vulkan 1.3** | Clang (`libstdc++`) CMake Release + `glslangValidator -V --target-env vulkan1.3` (46/46 stages) | **Verified** (CLI, lib, 120-tool MCP, headless tests) | **Verified** on bare-metal `NVIDIA L4 24GB` (driver `580.196.11`, Vulkan `1.4.312`, X11/Wayland/PulseAudio) | Verified unit/render (`Issue15_` 5/5 PASS; headless `--capture-rgba-stdout` readback follow-up open) | **Benchmarked** (`1920x1080` Bistro uncapped: `82.5 FPS`, `391 MB` RAM, `283 MB` VRAM, `4.49s` cook) | See [docs/LINUX_DESKTOP_VULKAN.md](LINUX_DESKTOP_VULKAN.md) & `#15` |
| **Linux (x64 / ARM64)** | **CUDA** | **Verified** (`OOO_ENABLE_CUDA=ON`, `nvcc` 13.0 multi-arch `sm_86;89;90;100`, `96/96` PTXAS `0B` spills) | Not enabled in default GitHub-hosted CI | **Verified** on bare-metal `NVIDIA L4 24GB` (`sm_89`, `compute-sanitizer` 0 errors/0 hazards, live `VK_KHR_external_memory_fd` `max_err=0.000000`) | Verified (`CudaDirectRender_` `284.1 FPS` @ `720p`, `Issue16_` 5-stage parity) | **Profiled** (`nsys` `1080p=6.27ms / 4K=31.36ms` + `ncu` kernel metrics) | See [docs/LINUX_CUDA_VALIDATION.md](LINUX_CUDA_VALIDATION.md) & `#20` |
| **Windows 10/11 (x64)** | **Direct3D 12 (SM 6.5 / DXR 1.1)** | MSVC v143 CMake Release + `dxc` SM 6.5 HLSL validation (`74` entries) | **Verified** on CI (`windows-dx12` lane, GPU tests guarded when headless) | **Verified** on bare-metal RTX 4070 SUPER host | **Verified** (`Bistro` localized visual parity gate in `benchmarks/ue5_comparison/README.md`) | **Benchmarked** (`1920x1080` uncapped offscreen on RTX 4070 SUPER) | D3D12 Debug Layer & GBV verification tracked in `#13`; SM 6.6 bindless upgrades in `#21` |
| **Windows 10/11 (x64)** | **CUDA Compute Interop** | Optional `OOO_ENABLE_CUDA=ON` (`nvcc` + DX12 shared handle/fence interop) | Off by default in hosted CI | **Verified** as DX12 compute companion on RTX 4070 SUPER | Paired with DX12 output | Included in DX12 + CUDA Bistro benchmark | CUDA Graphs/DLSS/FSR3 hook in `#16`; standalone CUDA/OptiX direct renderer in `#24` |

---

## 3. Source vs. Asset vs. Binary / ABI Compatibility

| Compatibility Dimension | Status | Supported Scope | Explicit Limits / Unsupported Cases |
| :--- | :--- | :--- | :--- |
| **Source Compatibility (`include/ue/`)** | **Partial / Scoped** | Clean-room C++20 header surface covering core `UObject`, `AActor`, `UWorld`, `ACharacter`, `UActorComponent`, `UStaticMeshComponent`, `USkeletalMeshComponent`, `UAbilitySystemComponent`, `FVector`/`FTransform`, `FString` (UTF-8), and `ooo-uht` reflection macros for tested gameplay modules compiled from source. | **Not** full API parity with upstream UE 5.x headers. Legacy UTF-16 `TCHAR` assumptions, editor-only Slate/UnrealEd APIs, and third-party engine plugins expecting upstream internal layouts require source adaptation. |
| **Asset Compatibility** | **Scoped / Tested** | Clean-room loaders for `.uproject` JSON, `.uasset`/`.umap` (UE 5.x v1018+ / Zen IoStore / OFPA), `.pak` v11 (`ooo cook`), Wavefront `.obj`/`.mtl`, glTF 2.0 (`.gltf`/`.glb`), OpenUSD ASCII (`.usda`) & Binary Crate (`.usdc`), `.wav`/Ogg Vorbis/Opus, and ACL multi-segment animations. | Pre-v1018 legacy `.uasset` versions, proprietary encrypted `.pak` formats, and undocumented custom serializer versions are unsupported. |
| **Binary / ABI Compatibility** | **Not Supported for Arbitrary Third-Party Binaries** | Native C++ game modules compiled against matching `ooo-engine` headers and toolchain (`libooo.dylib` / `libooo.so` / `ooo.dll`) with UUIDv7-stamped hot-reload copies. | **No drop-in ABI/binary compatibility** with precompiled third-party engine plugins or binaries built with different compilers/standard libraries. |

### Supported Compiler & Toolchain Matrix

| OS | Architecture | Supported Compiler / Runtime | Standard | Build System |
| :--- | :--- | :--- | :--- | :--- |
| macOS 13+ | `arm64` (Apple Silicon) | Apple Clang (Xcode 15+ / Command Line Tools, `libc++`) | C11 / C++20 | CMake 3.20+ or GNU Make |
| Linux (`ubuntu-24.04`) | `x86_64` | Clang 18+ (`libstdc++`) | C11 / C++20 | CMake 3.20+ or GNU Make |
| Windows 10/11 | `x64` | MSVC v143 (Visual Studio 2022, `/EHsc /std:c++20`) + Windows 10/11 SDK (`dxc`) | C11 / C++20 | CMake 3.20+ / Ninja or MSBuild |

---

## 4. Explicitly Unsupported & Pending Production Gates

- **Off-Host / NAT Production Internet Multiplayer Verification**: Authenticated transport v3 hardening (vendored `Monocypher 4.0.3` RFC 8439 ChaCha20-Poly1305 AEAD, RFC 7748 X25519, RFC 7693 BLAKE2b — note Cure53 `MON-01` audited `3.1.1`, not `4.0.3` or VioNet — move-only `VioNetCrypto` with non-evicting 256-key lifetime ceiling and private counter/replay mutators, X25519 forward-secret handshake with mutual `Accept` proof, strict observed-endpoint UDP replies, non-evicting 8,192 connect-salt ceiling, and nonce-safe retries, 128-bit salts with unified single-socket/multi-client non-evicting 4,096 retired-salt ceiling and atomic context rebuilds, confirmed `Rekey`/`RekeyAck`, and **default fail-closed** mandatory non-zero key enforcement with zero plaintext fallback across `UVioNetDriver`, `UVioNetSession`, `EngineHost`, and `McpServer`) is documented in [`docs/SECURITY_TRANSPORT_AUDIT.md`](SECURITY_TRANSPORT_AUDIT.md). Repository owner (`rbgran`) signed off on commit `c29c3bc` closing `#1` (`VioNetCrypto::IsProductionTransportApproved() == true`; maintainer/owner sign-off rather than a third-party external audit firm); off-host/NAT operation across distinct physical hosts remains unverified in CI.
- **Legacy Graphics & Character Encodings**: DirectX 9/10/11, OpenGL, OpenGL ES, WebGL, and UTF-16 `TCHAR` paths are intentionally omitted.
- **Virtualized macOS GPU Execution**: GitHub-hosted `macos-15` VMs cannot execute bare-metal Metal 3 hardware pipelines (`#12`).
- **Desktop Linux Windowing & Audio**: Verified via runtime `dlopen` X11 (`Xvfb`), Wayland (`weston --backend=headless`), PulseAudio (`module-null-sink`), and native NVIDIA Vulkan 1.4.312 (`#15`, [docs/LINUX_DESKTOP_VULKAN.md](LINUX_DESKTOP_VULKAN.md)). AMD RADV / Intel ANV runners and headless Vulkan `--capture-rgba-stdout` readback remain follow-ups.
- **Standalone CUDA/OptiX Direct Rendering**: CUDA is currently a compute/simulation companion paired with DX12 or Vulkan 1.3; standalone direct rendering is tracked in `#24`.

---

## 5. Sample & Fixture Provenance

| Category | Location | License / Provenance | Required for CI? |
| :--- | :--- | :--- | :---: |
| **Redistributable Engine Fixtures** | `fixtures/` (`sample_box.obj`, `sample_scene.usda`, `sample_project/SampleProject.uproject`) | **CC0-1.0** (clean-room original fixtures checked into this repo) | **Yes** (always verified by `PlatformMatrix_` tests) |
| **Bistro Cross-Engine Benchmark** | `benchmarks/ue5_comparison/` | **CC BY 4.0** (Amazon Lumberyard Bistro via ORCA, downloaded on demand by `reproduce.py`, never checked in) | No (manual bare-metal GPU benchmark) |
| **Optional Local Sample Projects** | `OOO_ACTIONROGUELIKE_DIR`, `OOO_CROPOUT_DIR`, `OOO_SAMPLE_UPROJECT` | External user-supplied third-party sample projects (not redistributed) | No (tests emit explicit `SKIP` when absent) |

---

## 6. Reproducible Benchmark Conditions & Per-Commit Evidence

Benchmark claims in `benchmarks/ue5_comparison/README.md` are valid **only** under their disclosed conditions:
- Exact host CPU, RAM, GPU model, VRAM, OS version, driver version, resolution (`1920x1080` offscreen uncapped, VSync OFF), frame count (`2160` frames at fixed 36 s trajectory), and backend flags (`--rhi dx12` with CUDA compute interop) must be reported alongside every result.
- Visual parity gates (`verify_visual_parity` thresholds: luminance delta, R/B warmth ratio, SSIM, Sobel edge correlation, tile RGB error, chroma/purple outlier %) must pass and known visual differences must remain disclosed.

### Generating Per-Commit Platform Evidence

Use the portable stdlib-only collector `scripts/collect_platform_evidence.py` to generate a commit-stamped JSON and Markdown evidence bundle on any host or CI runner:

```sh
python3 scripts/collect_platform_evidence.py \
  --test-bin ./build/ooo-tests \
  --cli-bin ./build/ooo \
  --out-json build/platform-evidence.json \
  --out-md build/platform-evidence.md
```

Each bundle records commit SHA, OS/architecture, test outcomes (`passed`, `skipped` with explicit `skip_reason`, `failed`), headless MCP 120-tool verification status, checked-in fixture SHA-256 digests, and the automatically classified evidence tier.
