# ooovio-engine Architecture

This document summarizes the module structure, design invariants, and rendering/simulation pipelines of `ooovio-engine`.

## Directory Layout

```text
ooovio-engine/
├── include/
│   ├── ooovio/           # Native engine public headers (75 headers, clean-room C11/C++20)
│   └── ue/               # Drop-in source compatibility header surface (179 headers)
├── src/
│   ├── core/             # UUIDv7, BLAKE3, GC, JobSystem (VioJobs), Telemetry, CoreRuntime
│   ├── assets/           # .uasset/.umap/OFPA/Zen IoStore/v11 .pak, VioLZ, ACL, glTF/OBJ, OpenUSD
│   ├── audio/            # 48 kHz CoreAudio backend, Hadamard FDN Reverb, EQ, Compressor, Submixes
│   ├── ui/               # TrueType SDF font rasterizer (VioFont) & retained VioUI widgets
│   ├── ai/               # BVH NavMesh, BehaviorTree, EQS, Perception, StateTree, SmartObjects, RVO, Mass ECS
│   ├── net/              # Bit-packed replication, rollback netcode, spatial interest, lag-comp, .vioreplay
│   ├── physics/          # 32B SAH BVH, GJK+EPA, CCD, joints, Featherstone ABA, XPBD cloth/tet, Voronoi, Pacejka
│   ├── engine/           # World, Actor, Character, Animation, ControlRig, Groom, PCG, DynamicMesh, VioScript + ARM64 NEON JIT
│   ├── rhi/
│   │   ├── metal/        # Apple Silicon Metal 3 backend + ooovio_metal.metal + macOS Cocoa window
│   │   ├── vulkan/       # Cross-platform Vulkan 1.3 backend + 46-stage ooovio_vulkan.glsl
│   │   ├── dx12/         # Windows Direct3D 12 backend + SM 6.5 ooovio_dx12.hlsl + Win32 window
│   │   ├── cuda/         # NVIDIA CUDA compute RHI + .cu kernels (skinning, meshlet cull, BVH, normals)
│   │   └── *.cpp         # Renderer, RenderGraph (RDG), MaterialCompiler, VioGpuScene SoA, Meshlets, SDF GI, VSM, RVT, Fluid/Ocean
│   └── tools/            # CLI (ooovio), Native 120-tool MCP Server, Agent API, UHT, Module Builder, Hot Reload
├── tests/                # 69 test files (305 unit, integration, RHI, shader, MCP, and determinism tests)
├── scripts/              # Cross-platform build & local Vulkan setup scripts
├── docs/                 # Architecture and developer documentation
└── .github/workflows/    # Multi-OS GitHub Actions CI (macOS, Linux, Windows)
```

## Core Engineering Invariants

1. **Time-Sorted UUIDv7 Everywhere**: All runtime entities, assets, components, materials, meshes, latent actions, and network sessions are keyed and looked up strictly by RFC 9562 `Uuid7` IDs — never by mutable human-readable display names.
2. **Compact Cache-Line GPU PODs**: `GpuVertex` (32B), `GpuSkinVertex` (64B), `FVioMeshlet` (64B), `BVHNode` (32B), `FVioGpuSceneInstance` (128B), and `GpuFrameConstants` (2,240B) are `static_assert`-verified and shared bit-identically across Metal 3, Vulkan 1.3, Direct3D 12, and CUDA.
3. **Clean-Room Boundaries**: Native engine implementation lives strictly under `include/ooovio/` and `src/`. Compatibility shims in `include/ue/` remain isolated so game modules compile cleanly without polluting native subsystems.
4. **Deterministic Simulation & Rollback**: Physics, rollback networking (`FVioDeterministicRollbackManager`), and lockstep `.vioreplay` archives hash world state with BLAKE3 and verify bit-exact convergence after delayed remote inputs.
5. **AI-Agent Native Control**: `src/tools/mcp_server.cpp` exposes 120 structured JSON-RPC 2.0 MCP tools directly over engine state, rendering, profiling, composition analysis, and autonomous multi-world QA swarms — routing all engine diagnostics strictly to `stderr`.

## Render Graph Pipeline (`Renderer::RenderWorld`)

1. **Persistent GPU Scene Sync & Compute Sim**: `FVioGpuSceneBuffer` dirty-range SoA upload, GPU compute skinning + morph blending, live GPU XPBD cloth & local-space GPU groom hair stepping (`r.Physics.GpuClothHair`), and 3D fluid / Stockham FFT ocean compute passes.
2. **Shadow & Light Culling Passes**: Texel-snapped 3-cascade 2048×2048×3 PCF CSM, 4-slot local spot shadows, 24-face omnidirectional cubemap point shadows, Virtual Shadow Maps (VSM), and 16×9×24 Clustered Forward+ culling (up to 1,024 dynamic lights).
3. **Geometry & Uber-Material Visibility Buffer**: GPU-driven indirect draw culling / two-phase Hi-Z occlusion + `VioVisBuf` hybrid HW/SW micro-triangle rasterization, 16×16 tile classification, deferred bindless shading, and HW+SW depth resolve.
4. **Lighting, GI & Post-Processing**: Half-res GTAO + bilateral blur, Spatial-Hashed Sparse Brick SDF GI + 5×5 À-Trous bilateral denoiser, HWRT / ReSTIR / SVGF, volumetric fog froxels, SSR, auto-exposure, 5-pass Dual-Kawase bloom, `VioTAA` / ACES tonemapping, and SDF `VioUI` HUD overlay.

## RHI Backend Parity Matrix

| Capability | Metal 3 | Vulkan 1.3 | Direct3D 12 | CUDA |
| :--- | :---: | :---: | :---: | :---: |
| Compute Skinning & Morphs | Live | Live | SM 6.5 HLSL | `.cu` Kernel |
| PBR Hybrid MRT + CSM + Clustered Lights | Live | Live (46 stages) | SM 6.5 HLSL | — |
| Omnidirectional Cubemap Point Shadows | Live | Live | SM 6.5 HLSL | — |
| Uber-Material `VioVisBuf` (SW+HW) | Live | Live | Parity API | — |
| Spatial-Hashed Sparse Brick SDF GI | Live | Live | SM 6.5 HLSL | Probe Trace |
| Pure-GPU 3D Fluid & FFT Ocean | Live | Live | Parity API | — |
| GPU XPBD Cloth & Groom Hair | Live | Parity API | Parity API | — |
| Hardware Ray Tracing / BVH Queries | Metal 3 RT | Ray Query GLSL | DXR / SM 6.5 | BVH Kernel |
