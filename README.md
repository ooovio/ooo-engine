# ooo-engine

A clean-room, high-performance **C11 / C++20** 3D game engine engineered for **Apple Silicon Metal 3**, **Vulkan 1.3**, **Direct3D 12**, **NVIDIA CUDA compute interop**, and **AI-agent workflows**. It provides clean-room `.uproject` / `.uasset` / `.pak` / OpenUSD / glTF asset loaders, a scoped source-level `UObject` C++20 compatibility header surface (`include/ue/`), interactive desktop runtime support on verified host tiers, and a native **Model Context Protocol (MCP) server (`ooovio mcp`)** exposing **120 live engine tools** for programmatic control and autonomous QA playtesting.

> **Compatibility & Verification Scope**: See **[docs/PLATFORM_MATRIX.md](docs/PLATFORM_MATRIX.md)** for the evidence-backed matrix separating compile-only/shader-validated, headless/CPU fallback, real-device GPU runtime, visual parity, performance benchmarks, and source vs. asset vs. binary/ABI compatibility boundaries (arbitrary third-party binary plugin ABI drop-in is not supported).

Legacy engine baggage (UTF-16 `TCHAR`, legacy DX9/10/11, OpenGL, and pre-v1018 shims) is intentionally omitted in favor of UTF-8 strings, double-precision world coordinates, compact cache-line GPU structures, and RFC 9562 time-sorted **UUIDv7** internal identifiers everywhere.

---

## Core Architecture & Capabilities

| Subsystem | Tech | Source |
| :--- | :--- | :--- |
| **Native MCP Server & AI QA** | `ooovio MCP` | `src/tools/mcp_server.cpp` |
| **Hybrid AAA Rendering & Uber-VisBuf** | Metal 3 / Vulkan 1.3 / D3D12 / CUDA | `src/rhi/` |
| **Cross-Platform RHI Backends** | 4 GPU Backends | `src/rhi/{metal,vulkan,dx12,cuda}/` |
| **ARM64 NEON JIT & VioScript VM** | `VioScript` / `VioJIT` | `src/engine/vio_script_*.cpp` |
| **Physics, Live GPU Cloth/Groom & Sim** | `VioPhysics` / `VioSim` / `VioGroom` | `src/physics/`, `src/engine/vio_groom.cpp` |
| **Procedural Geometry, PCG & Streaming** | `VioDynamicMesh` / `VioPCG` / `VioStream` | `src/engine/` |
| **Animation, Rigging & Motion Warping** | `VioAnim` / `VioControlRig` | `src/engine/animation.cpp`, `vio_anim_ext.cpp` |
| **AI, Navigation & Mass Crowd ECS** | `VioNav` / `VioAI` / `VioMass` | `src/ai/` |
| **Deterministic Rollback Netcode & Replay** | `VioNet` / `VioReplay` | `src/net/` |
| **Assets, OpenUSD, Audio & SDF UI** | `VioAssets` / `VioUSD` / `VioAudio` / `VioUI` | `src/assets/`, `src/audio/`, `src/ui/` |

### Subsystem Highlights

- **Native MCP Server & AI QA (`ooovio MCP`):** JSON-RPC 2.0 stdio server (`Content-Length` and newline framing, stderr-isolated logs) exposing **120 live engine tools**, **8 resources**, and **2 prompts** — headless & interactive windowed modes (`--headless` / `--windowed`), live `.uproject` loading, input injection, composition & lighting telemetry (`scene_analyze_composition_and_lighting`), autonomous multi-world playtest QA swarm (`qa_run_autonomous_playtest_swarm`), GPU scene SoA inspector, JIT benchmarking, rollback determinism tests, and uber-material visibility buffer controls.
- **Hybrid AAA Rendering & Uber-VisBuf:** **Uber-Material `VioVisBuf`** (16×16 tile classification, 32-slot bindless textures, 9-tap CSM shadows, clustered lights, 128-tri SW micro-triangle rasterizer + HW+SW depth resolve), **Spatial-Hashed Sparse Brick SDF GI** (O(1) 2048-bucket GPU probe hash, C1 cubic falloff, soft SDF penumbra, 5×5 À-Trous bilateral denoiser), **Persistent GPU-Resident Scene SoA** (100k+ instances, dirty-bit range coalescing), 3-cascade 2048×2048×3 PCF CSM, 4-slot local spot & 24-face omnidirectional cubemap point shadows, 1,024 Clustered Forward+ lights, Pure-GPU 3D Fluid & Stockham FFT Ocean, HWRT BLAS/TLAS + ReSTIR + SVGF, VSM, RVT, Half-Res GTAO, Dual-Kawase Bloom, and `VioTAA` / `MetalFX` / Vulkan TAAU (per-OS runtime tier tracked in [docs/PLATFORM_MATRIX.md](docs/PLATFORM_MATRIX.md)).
- **Cross-Platform RHI Backends:** Bit-identical compact GPU PODs (`32B GpuVertex`, `64B GpuSkinVertex`, `64B FVioMeshlet`, `32B BVHNode`, `128B FVioGpuSceneInstance`); **Metal 3** (`-std=metal3.0 -Wall`, bare-metal Apple Silicon verified), **Vulkan 1.3** (`46` GLSL stages validated by `glslangValidator`, Wayland/Xlib WSI dispatch), **Direct3D 12** (SM 6.5/6.6 HLSL `dxc`-validated + RTX 4070 SUPER verified), and **NVIDIA CUDA** (optional compute companion with reusable CUDA Graphs & upscaler hook, `OOOVIO_ENABLE_CUDA=OFF` by default).
- **ARM64 NEON JIT & VioScript VM:** Native ARM64 & NEON SIMD machine-code JIT compiler for register-VM scripts and PCG batch graphs (`PcgHashNoiseBatch`, `PcgDensityFilterAndTransformBatch`), sub-millisecond hot-reloadable `FVioArm64JitHotCache`, and ~7× verified speedup over scalar PCG evaluation.
- **Physics, Live GPU Cloth/Groom & Sim:** 32B binned-SAH BVH, 3D GJK+EPA, swept CCD, 6-type joint solver, Featherstone ABA articulated bodies, XPBD tetrahedral soft bodies, **live GPU XPBD cloth & GPU groom hair stepping** integrated into `Renderer::RenderWorld` (`r.Physics.GpuClothHair`), 3D Voronoi destruction, Gerstner/FFT water + multi-pontoon buoyancy, Pacejka 4-wheel vehicles, and cubic Hermite splines.
- **Procedural Geometry, PCG & Streaming:** Watertight `48×48` procedural island welding & stylized coastal elevation-band scatter, 9-node `UVioPCGGraph` DAG with NEON JIT execution, Streaming Data Layers & HLOD proxies (`FVioDataLayerManager`, `FVioHLODProxy`), async `UVioAssetManager`, `UVioGameFeatureSubsystem`, localization, and BLAKE3-verified save games.
- **Animation, Rigging & Motion Warping:** Native ACL multi-segment decoder, 1D/2D BlendSpaces, State Machines, AnimMontages, Inertializer, 27-channel `UVioMotionMatcher`, Orientation & Stride Warping, Predictive Foot-Lock, Full-Body IK (FBIK), IK Retargeter, and physical animation ragdoll blending.
- **AI, Navigation & Mass Crowd ECS:** BVH-baked A* NavMesh with incremental rebuild & off-mesh links, Behavior Trees, EQS, Sight/Hearing/Damage Perception, Hierarchical StateTree, Smart Objects, ORCA/RVO crowd avoidance, and archetype SoA `FVioMassEntityManager` (100k+ entities).
- **Deterministic Rollback Netcode & Replay:** Cross-OS no-FMA BLAKE3 world-state checksums, ring-buffer checkpoint rollback & deterministic resimulation (`FVioDeterministicRollbackManager`), spatial interest grid, lag-compensated hitscan rewind, quantized delta replication, vendored **Monocypher 4.0.3** RFC 8439 ChaCha20-Poly1305 AEAD & X25519 forward-secret transport, `VioLZ` packet compression, and integrity-verified `.vioreplay` persistence.
- **Assets, OpenUSD, Audio & SDF UI:** Multi-version `.uasset`/`.umap`/OFPA/Zen IoStore/v11 `.pak` loaders, `VioLZ`, `.glb`/`.gltf`/`.obj`/`.wav`/AVFoundation media, **OpenUSD** (`UsdSkel`, layer composition, binary `.usdc` Crate round-trip), 48 kHz CoreAudio / PipeWire / PulseAudio / ALSA DSP (Hadamard FDN reverb, EQ, compressor, submix graph, BVH occlusion, polyphonic synth), and TrueType SDF typography + retained `VioUI` widgets.

---

## Building & Running

### Quick Start (macOS / Linux Makefile)

```sh
# Build engine library, CLI (build/ooovio), and unit test suite (build/ooovio-tests)
make -j

# Validate Metal 3 & all 46 live Vulkan 1.3 GLSL stages
make validate-shaders

# Run unit tests (or pass --json-out build/test-report.json for structured output)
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

## Portable Test Configuration & Redistributable Fixtures

The unit test suite is self-contained and includes clean-room CC0-1.0 redistributable fixtures under [fixtures/](fixtures/README.md) (`.obj`, OpenUSD `.usda`, and a minimal `.uproject`), so verification runs cleanly without private external sample projects. Tests that require hardware unavailable on a host (such as bare-metal Metal 3 on paravirtual VMs) emit explicit `SKIP` outcomes with `skip_reason`. Optional environment variables point integration tests at local sample projects when available:

| Environment Variable | Purpose | Default |
| :--- | :--- | :--- |
| `OOOVIO_TEST_ARTIFACT_DIR` | Directory where visual test PNGs are written | `<temp_dir>/ooovio-test-artifacts` |
| `OOOVIO_ACTIONROGUELIKE_DIR` | Optional ActionRoguelike sample root | `$HOME/ActionRoguelike` (skipped if absent) |
| `OOOVIO_SAMPLE_UPROJECT` | Optional sample `.uproject` path | Skipped if unset |
| `OOOVIO_CROPOUT_DIR` | Optional Cropout sample root | `$HOME/CropoutSampleProject53` or `/tmp/CropoutSampleProject53` (skipped if absent) |

---

## Documentation & Governance

- [docs/PLATFORM_MATRIX.md](docs/PLATFORM_MATRIX.md) — Evidence-backed OS/backend/ABI compatibility matrix, unsupported cases, fixture provenance, and benchmark conditions
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Subsystem layout, GPU POD invariants, and RHI pipeline architecture
- [docs/MACOS_METAL3_CI.md](docs/MACOS_METAL3_CI.md) — Bare-metal Apple Silicon Metal 3 CI runner setup and explicit `SKIP` verification
- [fixtures/README.md](fixtures/README.md) — Clean-room CC0-1.0 redistributable test fixtures
- [GitHub Issues](https://github.com/ooovio/ooo-engine/issues) — Tracked bugs, platform bring-up, and engineering roadmap
- [CONTRIBUTING.md](CONTRIBUTING.md) — SDLC workflow, coding standards, shader validation, and verification checklist
- [.github/workflows/ci.yml](.github/workflows/ci.yml) — Multi-platform CI (macOS Apple Silicon, Linux Clang + Vulkan 1.3 GLSL validation, Windows MSVC + Direct3D 12 HLSL validation)

---

## Per-Commit Verification Evidence

Rather than relying on static README test counts, generate live commit-stamped JSON and Markdown verification evidence on any host or CI runner:

```sh
python3 scripts/collect_platform_evidence.py \
  --test-bin ./build/ooovio-tests \
  --cli-bin ./build/ooovio \
  --out-json build/platform-evidence.json \
  --out-md build/platform-evidence.md
```

See [docs/PLATFORM_MATRIX.md](docs/PLATFORM_MATRIX.md) for current verification tiers across macOS ARM64, Linux x64, and Windows x64.
- **Live MCP Server**: `./build/ooovio mcp --headless` — exit `0`, **120 live tools** registered.
- **Hygiene**: `0` trademarked names, `0` hardcoded machine/user paths, `0` secrets.

---

## License

`ooo-engine` is released under the [MIT License](LICENSE).
