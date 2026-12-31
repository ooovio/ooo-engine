# ooo-engine

A clean-room, high-performance **C11 / C++20** 3D game engine (**420+ files, ~209K LOC**) engineered for **Apple Silicon Metal 3**, **Vulkan 1.3**, **Direct3D 12**, **NVIDIA CUDA**, and **AI-agent workflows**. It delivers drop-in `.uproject` / `.uasset` / `UObject` C++ source and binary compatibility, full interactive desktop playability, and a native **Model Context Protocol (MCP) server (`ooovio mcp`)** exposing **120 live engine tools** that replace a legacy GUI editor with full programmatic control and autonomous QA playtesting.

Legacy engine baggage (UTF-16 `TCHAR`, legacy DX9/10/11, OpenGL, and pre-v1018 shims) is intentionally omitted in favor of UTF-8 strings, double-precision world coordinates, compact cache-line GPU structures, and RFC 9562 time-sorted **UUIDv7** internal identifiers everywhere.

---

## Core Architecture & Capabilities

| Subsystem | Original Tech | Location | Highlights |
| :--- | :--- | :--- | :--- |
| **Native MCP Server & AI QA** | **ooovio MCP** | `src/tools/mcp_server.cpp` | JSON-RPC 2.0 stdio server (`Content-Length` & newline framing, stderr-isolated logs) exposing **120 live engine tools**, **8 resources**, and **2 prompts** — headless & interactive windowed modes (`--headless` / `--windowed`), live `.uproject` loading, input injection, composition & lighting telemetry (`scene_analyze_composition_and_lighting`), autonomous multi-world playtest QA swarm (`qa_run_autonomous_playtest_swarm`), GPU scene SoA inspector, JIT benchmarking, rollback determinism tests, and uber-material visibility buffer controls |
| **Hybrid AAA Rendering & Uber-VisBuf** | **Metal 3 / Vulkan 1.3 / D3D12 / CUDA** | `src/rhi/` | **Zero-Stutter Uber-Material `VioVisBuf`** (16×16 tile classification, 32-slot bindless textures, 9-tap CSM shadows, clustered lights, 128-tri SW micro-triangle rasterizer + HW+SW depth resolve across Metal 3 & live Vulkan 1.3), **Spatial-Hashed Sparse Brick SDF GI** (O(1) 2048-bucket GPU probe hash, C1 cubic falloff, soft SDF penumbra, 5×5 À-Trous bilateral denoiser), **Persistent GPU-Resident Scene SoA** (100k+ instances, dirty-bit range coalescing), 3-cascade 2048×2048×3 PCF CSM, 4-slot local spot & 24-face omnidirectional cubemap point shadows, 1,024 Clustered Forward+ lights, Pure-GPU 3D Fluid & Stockham FFT Ocean, HWRT BLAS/TLAS + ReSTIR + SVGF, VSM, RVT, Half-Res GTAO, Dual-Kawase Bloom, and `VioTAA` / `MetalFX` / Vulkan TAAU |
| **Cross-Platform RHI Parity** | **4 GPU Backends** | `src/rhi/{metal,vulkan,dx12,cuda}/` | Bit-identical compact GPU PODs (`32B GpuVertex`, `64B GpuSkinVertex`, `64B FVioMeshlet`, `32B BVHNode`, `128B FVioGpuSceneInstance`); **Metal 3** (`-std=metal3.0 -Wall`, 0 warnings), **Vulkan 1.3** (**46 live SPIR-V GLSL stages** validated by `glslangValidator`), **Direct3D 12** (SM 6.5 HLSL), and **NVIDIA CUDA** (skinning, meshlet cull, GI probe trace, BVH raycast kernels) |
| **ARM64 NEON JIT & VioScript VM** | **VioScript / VioJIT** | `src/engine/vio_script_*.cpp`, `src/engine/vio_pcg.cpp` | Native ARM64 & NEON SIMD machine-code JIT compiler for register-VM scripts and PCG batch graphs (`PcgHashNoiseBatch`, `PcgDensityFilterAndTransformBatch`), sub-millisecond hot-reloadable `FVioArm64JitHotCache`, and ~7× verified speedup over scalar PCG evaluation |
| **Physics, Live GPU Cloth/Groom & Sim** | **VioPhysics / VioSim / VioGroom** | `src/physics/`, `src/engine/vio_groom.cpp` | 32B binned-SAH BVH, 3D GJK+EPA, swept CCD, 6-type joint solver, Featherstone ABA articulated bodies, XPBD tetrahedral soft bodies, **live GPU XPBD cloth & GPU groom hair stepping** integrated into `Renderer::RenderWorld` (`r.Physics.GpuClothHair`), 3D Voronoi destruction, Gerstner/FFT water + multi-pontoon buoyancy, Pacejka 4-wheel vehicles, and cubic Hermite splines |
| **Procedural Geometry, PCG & Streaming** | **VioDynamicMesh / VioPCG / VioStream** | `src/engine/vio_dynamic_mesh.cpp`, `src/engine/vio_pcg.cpp`, `src/engine/vio_framework_ext.cpp` | Watertight `48×48` procedural island welding & stylized coastal heightfields, 9-node `UVioPCGGraph` DAG with NEON JIT execution, Streaming Data Layers & HLOD proxies (`FVioDataLayerManager`, `FVioHLODProxy`), async `UVioAssetManager`, `UVioGameFeatureSubsystem`, localization, and BLAKE3-verified save games |
| **Animation, Rigging & Motion Warping** | **VioAnim / VioControlRig** | `src/engine/animation.cpp`, `src/engine/vio_anim_ext.cpp`, `src/engine/vio_control_rig.cpp` | Native ACL multi-segment decoder, 1D/2D BlendSpaces, State Machines, AnimMontages, Inertializer, 27-channel `UVioMotionMatcher`, Orientation & Stride Warping, Predictive Foot-Lock, Full-Body IK (FBIK), IK Retargeter, and physical animation ragdoll blending |
| **AI, Navigation & Mass Crowd ECS** | **VioNav / VioAI / VioMass** | `src/ai/` | BVH-baked A* NavMesh with incremental rebuild & off-mesh links, Behavior Trees, EQS, Sight/Hearing/Damage Perception, Hierarchical StateTree, Smart Objects, ORCA/RVO crowd avoidance, and archetype SoA `FVioMassEntityManager` (100k+ entities) |
| **Deterministic Rollback Netcode & Replay** | **VioNet / VioReplay** | `src/net/`, `src/engine/vio_world_checkpoint.cpp` | BLAKE3 world-state checksums, ring-buffer checkpoint rollback & deterministic resimulation (`FVioDeterministicRollbackManager`), spatial interest grid, lag-compensated hitscan rewind, quantized delta replication, BLAKE3-CTR authenticated cipher, `VioLZ` packet compression, and integrity-verified `.vioreplay` persistence |
| **Assets, OpenUSD, Audio & SDF UI** | **VioAssets / VioUSD / VioAudio / VioUI** | `src/assets/`, `src/audio/`, `src/ui/` | Multi-version `.uasset`/`.umap`/OFPA/Zen IoStore/v11 `.pak` loaders, `VioLZ`, `.glb`/`.gltf`/`.obj`/`.wav`/AVFoundation media, **OpenUSD** (`UsdSkel`, layer composition, binary `.usdc` Crate round-trip), 48 kHz CoreAudio DSP (Hadamard FDN reverb, EQ, compressor, submix graph, BVH occlusion, polyphonic synth), and TrueType SDF typography + retained `VioUI` widgets |

---

## Building & Running

### Quick Start (macOS / Linux Makefile)

```sh
# Build engine library, CLI (build/ooovio), and 305-test suite (build/ooovio-tests)
make -j

# Validate Metal 3 & all 46 live Vulkan 1.3 GLSL stages
make validate-shaders

# Run all 305 unit tests
./build/ooovio test

# Verify repository hygiene (zero trademarked terms or hardcoded local paths)
make check-hygiene
```

### CMake (macOS / Linux / Windows Direct3D 12 / CUDA)

```sh
# Standard cross-platform CMake build
cmake -B build_cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build_cmake -j
./build_cmake/ooovio-tests

# Optional macOS local Vulkan 1.3 (MoltenVK + glslangValidator) setup
./scripts/setup_vulkan_macos.sh

# Windows x64 Direct3D 12 + HLSL SM 6.5 validation
pwsh ./scripts/build_dx12_win64.ps1

# Linux x86_64 / aarch64 CUDA compute build
./scripts/build_cuda_linux.sh
```

### Alternative: Ephemeral Docker Linux Build (macOS / Windows Hosts)

When developing on macOS or Windows, you can run the full Linux Clang/Ninja build, 46-stage Vulkan 1.3 GLSL validation, unit test suite, and 120-tool headless MCP smoke test inside an ephemeral, zero-password Ubuntu 24.04 container (`docker run --rm --init`, no registry login or `sudo` required). By default builds live in container-ephemeral `/tmp/build_linux` so your host working tree stays clean.

```sh
# macOS / Linux / Git Bash
./scripts/build_linux_docker.sh
./scripts/build_linux_docker.sh --filter core
./scripts/build_linux_docker.sh --keep-artifacts   # writes to build_linux_docker/
./scripts/build_linux_docker.sh --shell            # ephemeral interactive bash in /workspace
./scripts/build_linux_docker.sh --cleanup          # removes cached toolchain image on exit

# Standalone full-image build & test
docker build -f Dockerfile.linux -t ooo-engine-linux .
```

```powershell
# Windows PowerShell 5.1 / PowerShell 7+
.\scripts\build_linux_docker.ps1
.\scripts\build_linux_docker.ps1 -Filter core
.\scripts\build_linux_docker.ps1 -KeepArtifacts    # writes to build_linux_docker\
.\scripts\build_linux_docker.ps1 -Shell            # ephemeral interactive bash in /workspace
.\scripts\build_linux_docker.ps1 -Cleanup          # removes cached toolchain image on exit
```

### Native MCP Server (`ooovio mcp`)

```json
{
  "mcpServers": {
    "ooo-engine": {
      "command": "/path/to/ooo-engine/build/ooovio",
      "args": ["mcp", "--headless", "--width", "1280", "--height", "720"]
    }
  }
}
```

```sh
# Headless or windowed desktop MCP session on a .uproject
./build/ooovio mcp --project /path/to/Project.uproject --headless --width 1280 --height 720
./build/ooovio mcp --project /path/to/Project.uproject --windowed --width 1280 --height 720

# Interactive desktop play or CLI asset utilities
./build/ooovio run /path/to/Project.uproject --width 1280 --height 720
./build/ooovio build /path/to/Project.uproject
./build/ooovio inspect /path/to/Asset.uasset
./build/ooovio import /path/to/Model.glb
./build/ooovio cook /path/to/ContentDir /path/to/Game.pak
```

---

## Portable Test Configuration

All 305 unit tests are self-contained and pass cleanly on CI without external sample projects. Optional environment variables let you customize artifact output or point integration tests at local sample projects:

| Environment Variable | Purpose | Default |
| :--- | :--- | :--- |
| `OOOVIO_TEST_ARTIFACT_DIR` | Directory where visual test PNGs are written | `<temp_dir>/ooovio-test-artifacts` |
| `OOOVIO_ACTIONROGUELIKE_DIR` | Optional ActionRoguelike sample root | `$HOME/ActionRoguelike` (skipped if absent) |
| `OOOVIO_SAMPLE_UPROJECT` | Optional sample `.uproject` path | Skipped if unset |
| `OOOVIO_CROPOUT_DIR` | Optional Cropout sample root | `$HOME/CropoutSampleProject53` or `/tmp/CropoutSampleProject53` (skipped if absent) |

---

## Documentation & Governance

- [GitHub Issues](https://github.com/ooovio/ooo-engine/issues) — Tracked bugs, platform bring-up, and engineering roadmap
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Subsystem layout, GPU POD invariants, and RHI backend matrix
- [CONTRIBUTING.md](CONTRIBUTING.md) — SDLC workflow, coding standards, shader validation, and verification checklist
- [.github/workflows/ci.yml](.github/workflows/ci.yml) — Multi-platform CI (macOS Apple Silicon Metal 3, Linux Clang + Vulkan 1.3 GLSL validation, Windows MSVC + Direct3D 12 HLSL validation)

---

## Verification Status

- **Build (`Makefile` & `CMake`)**: `0` warnings, `0` errors (`-O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter`).
- **Metal 3 Shaders**: `xcrun -sdk macosx metal -std=metal3.0 -Wall` — `0` warnings, `0` errors.
- **Vulkan 1.3 Shaders**: `glslangValidator -V --target-env vulkan1.3` — **46 / 46** live stages pass.
- **Unit Test Suite**: **305 / 305 passed, 0 failed**.
- **Live MCP Server**: `./build/ooovio mcp --headless` — exit `0`, **120 live tools** registered.
- **Hygiene**: `0` trademarked names, `0` hardcoded machine/user paths, `0` secrets.

---

## License

`ooo-engine` is released under the [MIT License](LICENSE).
