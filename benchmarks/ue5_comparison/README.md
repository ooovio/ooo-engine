# ooo-engine vs Unreal Engine 5 — Bistro Benchmark

Reproducible, cross-platform side-by-side comparison running **Amazon Lumberyard Bistro** (**CC BY 4.0**, Amazon.com / NVIDIA ORCA) on **identical camera flythroughs** at true offscreen `1920x1080` with **uncapped FPS** (`VSync OFF`).

Produces a 45-second, `1920x1080`, `60fps` MP4 with synchronized flythrough footage and live telemetry (FPS avg & 1% low, frame time avg & P95, GPU time, RAM RSS, VRAM / unified memory, CPU %, GPU %, power W, temp C, threads, draw calls, triangles, cook/build time, launch-to-first-frame startup time, and engine disk footprint).

## Supported Platforms & Graphics Backends

| OS | `ooo-engine` Backend | UE 5.x Backend | Notes |
|---|---|---|---|
| **Windows 11/10** | DirectX 12 SM 6.5 / DXR 1.1 + CUDA interop (`--rhi dx12`) | DX12 SM6 + Lumen HW RT | Offscreen RTX/RDNA benchmarking eliminates RDP display caps |
| **macOS (Apple Silicon)** | Metal 3 (`--rhi metal`) | Metal SM6 | Unified memory reported automatically via `ioreg` / `system_profiler` |
| **Linux** | Vulkan 1.3 + CUDA interop (`--rhi vulkan`) | Vulkan SM6 | NVIDIA metrics via `nvidia-smi` |

> **Note on CUDA-direct**: Today, Windows runs DX12 SM 6.5 + CUDA compute interop (meshlet culling, BVH/GI ray queries, skinning/morphs, particle sim, VSM page marking, SVGF denoising). Standalone CUDA/OptiX direct rendering is tracked in [issue #24](https://github.com/ooovio/ooo-engine/issues/24).

## Prerequisites

- **Unreal Engine 5.x** installed (pass `--ue-dir <path>` or set `UE_ROOT`)
- Built **`ooo-engine`** binary (`ooo` / `ooo`, auto-detected from newest `build*` directory or pass `--ooo <path>`)
- **`ffmpeg`** and **`ffprobe`** on `PATH`
- **Python 3.10+** with `numpy`, `pillow`, `scipy`, `psutil`

### Linux Headless Prerequisites

On headless Ubuntu/Debian systems, install these runtime packages so UE 5.9.0 and Vulkan operate properly:
- **`libnspr4` and `libnss3`** — required by `UnrealEditor-Cmd` (`libUnrealEditor-MainFrame.so`) during `-run=Cook` (missing `libnspr4.so` causes `SIGSEGV`).
- **`Xvfb`** (e.g. `DISPLAY=:97 SDL_VIDEODRIVER=x11`) — provides an offscreen X11 surface for Vulkan capture.
- **Full NVIDIA Vulkan ICD** — compute-only driver packages omit graphics libraries; install `libnvidia-gl-*`, `libegl1`, `libgles2`, and run `sudo ldconfig`, then set `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` so Vulkan targets the hardware GPU instead of `llvmpipe`.

> **UE 5.9.0 Linux capture workaround**: Upstream `MovieRenderPipeline` hits a timing bug on Linux Vulkan (`MoviePipelineTiming.cpp:243`, producing frozen/inverted frames). On Linux, `reproduce.py` automatically switches Stage 4 to `AutomatedLevelSequenceCapture` with `-MovieWarmUpFrames=8`, `r.MotionBlurQuality 0`, hardware ray-tracing CVars, full Epic scalability (`sg.*Quality 3`), and auto-detected frame zero-padding.

## One-Command Reproduction

```bash
# Auto-detects OS, GPU, UE 5.x root, and newest ooo-engine build
python benchmarks/ue5_comparison/reproduce.py \
  --work-dir <bistro_project_dir> \
  --video-dir <video_output_dir>
```

First run automatically:
1. Downloads the `CC BY 4.0` Amazon Lumberyard Bistro GLB and license text into `<bistro_project_dir>/SourceAssets/`.
2. Builds `/Game/Maps/BistroPlaza`, `/Game/Maps/BistroFlythrough`, and `camera_path.json` (identical 36-second, 2160-frame trajectory).
3. Measures fresh **UE cook** vs **`ooo-engine` package** time, output size, and engine disk footprint.
4. Runs **UE 5 uncapped offscreen benchmark** + **MRQ 2160-frame 1080p60 capture**.
5. Runs **`ooo-engine` uncapped headless benchmark** + **2160-frame 1080p60 RGBA capture**.
6. Logs a per-second FPS comparison across the full 36-second timeline, runs an automated 11-gate localized visual parity check (`verify_visual_parity` — luminance delta, R/B color balance, average & worst-frame SSIM, Sobel edge correlation, per-pixel luma MAD, `|dLuma| > 35` shadow-outlier %, 8x8 tile RGB error max/P95, and chroma/purple outlier % across matched timestamps, using OpenCV when installed or NumPy/PIL otherwise), saves `visual_parity_sheet.jpg` + `bench_results.json` + `captures/telemetry_bundle.json`, and runs `video/render.sh` if present in `<video_output_dir>`.

Useful flags:
- `--rhi {auto,dx12,metal,vulkan,cuda}` — override graphics backend
- `--ue-dir <path>` / `--ooo <path>` — explicit engine locations
- `--skip-download`, `--skip-map-build`, `--skip-cook`, `--skip-render` — reuse previous stages
- `--allow-visual-mismatch` — bypass the automated visual parity gate failure

To render the final comparison video standalone from an existing `captures/` bundle:

```bash
cp -r benchmarks/ue5_comparison/video/* <video_output_dir>/
bash <video_output_dir>/render.sh
# Output: <video_output_dir>/out/ooo_vs_ue5_bistro.mp4
```

Pre-rendered comparison video artifacts:
- Windows RTX 4070 SUPER (DX12 + CUDA): [`videos/ooo_vs_ue5_bistro_4070_super_dx12.mp4`](../../videos/ooo_vs_ue5_bistro_4070_super_dx12.mp4)
- Windows RTX 4070 SUPER (Vulkan 1.3): [`videos/ooo_vs_ue5_bistro_4070_super_vulkan.mp4`](../../videos/ooo_vs_ue5_bistro_4070_super_vulkan.mp4)
- Linux NVIDIA L4 (Vulkan 1.3): [`videos/ooo_vs_ue5_bistro_l4_vulkan.mp4`](../../videos/ooo_vs_ue5_bistro_l4_vulkan.mp4)
- macOS Apple M5 Max (Metal 3): [`videos/ooo_vs_ue5_bistro_m5_max_metal.mp4`](../../videos/ooo_vs_ue5_bistro_m5_max_metal.mp4)

## Reference Results (Windows 11, RTX 4070 SUPER)

Host: `Intel(R) Core(TM) i9-14900F` (`24C / 32T`), `31.85 GB` RAM, `NVIDIA GeForce RTX 4070 SUPER` (`12282 MB`, driver `621.47`), `Unreal Engine 5.9.0`, `1920x1080` offscreen uncapped.

| Metric | Unreal Engine 5.9.0 | ooo-engine (DX12 + CUDA) | ooo-engine (Vulkan 1.3) | Vulkan vs UE5 |
|---|---:|---:|---:|---:|
| **Uncapped Avg FPS** | `141.5` *(DX12 run)* / `140.8` *(VK run)* | `146.4` | **`247.6`** | **1.76x faster** |
| **1% Low FPS** | `39.3` / `46.6` | `104.4` | **`199.9`** | **4.29x smoother** |
| **Frame Time (Avg / P95)** | `7.10 / 8.0 ms` | `6.83 / 8.85 ms` | **`4.04 / 4.7 ms`** | **1.76x lower avg** |
| **Per-Second Wins vs UE5** | — | `22/36` | **`35/36`** *(sec 19: -0.5 FPS)* | — |
| **Peak RAM RSS** | `6,739.0 MB` | `852.1 MB` | **`404.3 MB`** | **16.7x less RAM** |
| **Peak GPU VRAM** | `3,835.0 MB` | `1,431.0 MB` | **`1,205.0 MB`** | **3.18x less VRAM** |
| **Fresh Cook / Package Time** | `32.5 s` (`401 MB`) | `2.75 s` (`152 MB`) | **`2.90 s` (`153 MB`)** | **11.2x faster** |
| **Launch to Frame 1** | `11.04 s` | `3.64 s` | **`6.67 s`** | **1.66x faster** |
| **Engine Disk Footprint** | `31.43 GB` | `73.09 MB` | **`74.0 MB`** | **434.9x smaller** |
| **2160-Frame 1080p60 Capture** | `61.4 s` | `29.4 s` | **`24.8 s`** | **2.48x faster** |

*Note: UE5 CSV profiler did not emit per-frame draw/triangle columns (`n/a`); `ooo-engine` averaged `499` visible draw calls and `1,180,272` visible triangles/frame (DX12) / `1,178,882` visible triangles/frame (Vulkan). On Vulkan 1.3, moving from uncached inline readback + 1024px uncached shadows (`23.2 FPS`) to matrix-cached 2048px CSM, cached/sphere-culled point-light shadow cubemaps, cached host readback memory, lazy offscreen color readback, skipped large-scene pick/velocity passes, and draw-state deduplication delivered a **10.7x** uncapped FPS speedup (`23.2 -> 247.6 FPS`) and **4.1x** faster 2160-frame capture (`102.2 s -> 24.8 s`).*

### Strict Localized Visual Parity Gate (Matched 4s / 14s / 24s / 34s Frames)

- **DX12 + CUDA Status**: **PASS** (`numpy+pil`; `avg_dL=4.92`, `avg_dRB=0.040`, `avg_ssim=0.717`, `avg_edge=0.786`, `maxT=82.9`, `maxP95T=70.6`, `maxChroma=1.43%`, `maxPurp=0.000%`)
- **Vulkan 1.3 Status**: **PASS** (`numpy+pil`; `avg_dL=4.15 <= 6.0`, `avg_dRB=0.020 <= 0.055`, `avg_ssim=0.690 >= 0.69`, `avg_edge=0.750 >= 0.74`, `maxT=83.3 <= 84.0`, `maxP95T=71.5 <= 73.0`, `maxChroma=1.099% <= 1.50%`, `maxPurp=0.000% <= 0.02%`)
  - Per-timestamp Vulkan breakdown: `t=4s` (`dL=3.7, dRB=0.026, ssim=0.735, edge=0.758`), `t=14s` (`dL=2.4, dRB=0.002, ssim=0.587, edge=0.710`), `t=24s` (`dL=7.4, dRB=0.036, ssim=0.698, edge=0.770`), `t=34s` (`dL=3.1, dRB=0.016, ssim=0.741, edge=0.760`).
- **Key Vulkan Parity Fixes**: 2048px matrix-cached 3-cascade CSM with 5-plane orthographic caster culling (retaining casters between sun and cascade near plane), 16-tap Poisson PCF with cascade fallback, translucent alpha preservation (`srcAlpha=ZERO, dstAlpha=ONE`) for accurate opaque `amb_ratio`, pre-fog `direct_col` / `amb_col` split with froxel-gated aerial perspective (`flags & 128u`), 2-ring GTAO + 8-step screen-space contact micro-shadows + `surf_proxy`-gated SSGI, 64-bin GPU Auto-Exposure (`ae_hist_buf_` / `ae_state_buf_`), `MultiBounceAO`, and roughness-attenuated specular IBL.

*Known subtle visual differences vs UE 5.9.0 Lumen HW RT: (1) DXR window/glass reflections shade off-screen hits with per-instance mean albedo rather than full textured surface cache cards, so reflected cobbles/foliage appear smoother; (2) recessed doorways and under-awning valances have slightly deeper shadow contrast; (3) the shaded vertical red awning valance shows a minor saturation/coral shift (`1.43%` chroma outlier peak at `t=14s`); and (4) distant sunlit archway haze is slightly softer in UE 5.9.*

## Reference Results (Linux, NVIDIA L4 — Vulkan 1.3)

Host: `Ubuntu 24.04.5 LTS`, `Intel(R) Xeon(R) CPU @ 2.20GHz` (`4C / 8T`), `31.34 GB` RAM, `NVIDIA L4` (`23034 MB` VRAM, driver `580.196.11`), `Unreal Engine 5.9.0`, `1920x1080` offscreen uncapped.

| Metric | Unreal Engine 5.9.0 (Vulkan 1.3) | ooo-engine (Vulkan 1.3) | Delta |
|---|---:|---:|---:|
| **Uncapped Avg FPS** | `60.1` | **`134.7`** | **2.24x faster** |
| **1% Low FPS** | `28.8` | **`116.7`** | **4.05x smoother** |
| **Frame Time (Avg / P95)** | `16.63 / 23.87 ms` | **`7.42 / 8.11 ms`** | **2.24x lower avg** |
| **Per-Second Wins vs UE5** | — | **`36/36`** *(+46.4 to +118.5 FPS)* | — |
| **Peak RAM RSS** | `5,990.7 MB` | **`308.3 MB`** | **19.4x less RAM** |
| **Peak GPU VRAM** | `3,114.0 MB` | **`290.0 MB`** | **10.7x less VRAM** |
| **Fresh Cook / Package Time** | `523.05 s` (`379.54 MB`) | **`4.559 s` (`108.13 MB`)** | **114.7x faster** |
| **Launch to Frame 1** | `33.01 s` | **`6.78 s`** | **4.87x faster** |
| **Engine Disk Footprint** | `81.44 GB` | **`77.76 MB`** | **1,072.5x smaller** |
| **2160-Frame 1080p60 Capture** | `90.7 s` (`MAD=72.6`) | **`87.2 s` (`MAD=77.21`)** | **1.04x faster** |

*Note: `ooo-engine` averaged `500` visible draw calls and `1,182,989` visible triangles/frame (`cpu_tick_ms=0.06 ms`); UE5 CSV did not emit draw/triangle counts. Cross-OS determinism: `ooo-engine` Vulkan rendered `MAD=77.21` identically on both Linux NVIDIA L4 and Windows RTX 4070 SUPER (`dt=0` alignment verified against UE5 with minimum mean MAE `23.74` across `-2f..+2f`).*

- **Visual Parity Gate vs UE 5.9.0 Linux Vulkan (`numpy+pil`)**: `avg_dL=3.38` (`<= 6.0` PASS), `avg_dRB=0.027` (`<= 0.055` PASS), `avg_edge=0.751` (`>= 0.74` PASS), `maxChroma=1.175%` (`<= 1.50%` PASS), `maxPurp=0.000%` (`<= 0.02%` PASS). Near-threshold misses occurred only at `t=14s`: `avg_ssim=0.689` (`< 0.69`), `maxT=90.1` (`> 84.0`), `maxP95T=77.7` (`> 73.0`).
  - Per-timestamp breakdown: `t=4s` (`dL=4.0, dRB=0.034, ssim=0.733, edge=0.757, maxT=84.1, p95T=61.7`), `t=14s` (`dL=0.6, dRB=0.017, ssim=0.586, edge=0.712, maxT=90.1, p95T=77.7`), `t=24s` (`dL=6.5, dRB=0.031, ssim=0.697, edge=0.774, maxT=71.8, p95T=67.5`), `t=34s` (`dL=2.4, dRB=0.024, ssim=0.741, edge=0.760, maxT=69.1, p95T=58.2`).

### Feature Parity (Live GPU Passes Only — 79/79 DX12 HLSL Entry Points Verified via DXC SM 6.5/6.6)

- **Unreal Engine 5.9.0**: DX12 SM6, Lumen GI & Reflections (HW RT), RT Shadows & Skylight, Virtual Shadow Maps, Virtual Textures, Mesh Distance Fields, Epic Scalability.
- **ooo-engine (DX12)**: DX12 SM 6.5 / CUDA Interop, Early-Z `[earlydepthstencil]` opaque PBR split (`pbr_mrt_opaque_ps`) + masked/translucent 3-MRT HDR G-buffer (`RGBA16F` hdr_color + `RGBA16F` normal_rough + `RGBA8` sqrt-albedo/metallic for physical albedo-multiplied GI & roughness/metallic Fresnel), Marschner + Dual-Scattering physical hair/fur BSDF, 6-octave trochoidal water normals + emerald wave-crest SSS + physical `F0=0.02` Fresnel, view-dependent foliage SSS, exact IEC 61966-2-1 `SRGBToLinear`, inline DXR 1.1 `RayQuery` multi-bounce GI (with linear mean texture albedo per TLAS instance) + half-res sharp DXR specular reflections & 2-ray sky-visibility/cavity AO (`rt_refl_ao_cs` + bilateral/temporal denoiser with matte-pixel skip) + ReSTIR temporal/spatial resampling + 2-pass SVGF temporal & À-Trous denoising ([issue #25](https://github.com/ooovio/ooo-engine/issues/25)), GPU 16K Virtual Shadow Maps (`FVioVirtualShadowMap` with Z-quantized clipmaps, scroll-immune physical tile mask, 5-tap penumbra early-out, hardware slope-scaled depth bias & 4096×4096 atlas) + 3D Clustered Forward+ light culling + GPU Meshlet Cull + SM 6.5 Hardware Mesh Shaders + depth-masked 3D Volumetric Clouds ([issue #26](https://github.com/ooovio/ooo-engine/issues/26)), GPU Prefiltered Sky IBL (multi-scattering horizon haze) & GGX BRDF LUT, commutative SplitMix64-cached 3-Cascade CSM (4-tap early-out) & Point Shadows (UE 5.9 `ELightUnits::Unitless` = `16/10000` parity), 5-mip GPU Hi-Z Pyramid, Half-Res GTAO (linear `inv_view_proj` basis + IGN rotation) + shadowed-pixel-skipped Contact Shadows + VioGI, `160×90×64` 3D Froxel Volumetric Fog, 64-bin GPU Auto-Exposure, 5-pass 3-mip circular Dual-Kawase Bloom pyramid, Karis-weighted 5-tap Catmull-Rom VioTAA + anti-ringing CAS + `-0.5` TAA mip bias + exact UE 5.9 `ExpandGamut=1.0` / `BlueCorrection=0.6` / `FilmToneMap` ACES Filmic Tonemap, Sparse Brick SDF GI, RK2/MacCormack GPU 3D Navier-Stokes Fluid, over-relaxed Jacobi GPU XPBD Cloth with curl wind & Coulomb friction, Dynamic FTL GPU Groom Hair, and real hardware `ID3D12QueryHeap` per-pass timestamps. Remaining open DX12 parity items: `r.VioVisBuf` ([issue #23](https://github.com/ooovio/ooo-engine/issues/23)) and standalone CUDA/OptiX renderer ([issue #24](https://github.com/ooovio/ooo-engine/issues/24)).

## Reference Results (macOS, Apple M5 Max)

Host: `Apple M5 Max` (`18C / 18T`), `128.0 GB` unified RAM, `Apple M5 Max` GPU (`Metal 3`, `Darwin 27.3.0`), `Unreal Engine 5.9.0`, `1920x1080` offscreen uncapped.

| Metric | Unreal Engine 5.9.0 (Metal 3) | ooo-engine (Metal 3) | Metal 3 vs UE5 |
|---|---:|---:|---:|
| **Uncapped Avg FPS** | `39.6` | **`188.2`** *(peak `288.2`)* | **4.75x faster** |
| **1% Low FPS** | `10.5` | **`121.4`** | **11.56x smoother** |
| **Frame Time (Avg / P95)** | `25.25 / 45.05 ms` | **`5.31 / 7.40 ms`** | **4.76x lower avg** |
| **Per-Second Wins vs UE5** | — | **`36/36`** *(+101.8 to +235.1 FPS)* | — |
| **Peak RAM RSS** | `3,513.9 MB` | **`429.3 MB`** | **8.19x less RAM** |
| **Peak GPU VRAM** | `11,608.0 MB` | **`4,801.6 MB`** *(avg `4,362.0 MB`)* | **2.42x less VRAM** |
| **Fresh Cook / Package Time** | `36.74 s` (`711.45 MB`) | **`2.10 s` (`107.04 MB`)** | **17.5x faster** |
| **Launch to Frame 1** | `28.14 s` | **`1.03 s`** | **27.3x faster** |
| **Engine Disk Footprint** | `44.55 GB` | **`53.89 MB`** | **846.5x smaller** |
| **2160-Frame 1080p60 Capture** | `136.9 s` | **`45.1 s`** | **3.04x faster** |

*Note: UE5 CSV profiler did not emit per-frame draw/triangle columns (`n/a`); `ooo-engine` averaged `509` visible draw calls and `1,197,595` visible triangles/frame on Metal 3 (`0.04 ms` CPU tick).*

### Strict 11-Gate Localized Visual Parity — macOS Metal 3 (Matched 4s / 14s / 24s / 34s Frames)

- **Metal 3 Status**: **PASS** (`numpy+pil`; `avg_dL=5.22 <= 6.0`, `avg_dRB=0.033 <= 0.055`, `avg_ssim=0.786 >= 0.69`, `min_ssim=0.714 >= 0.65`, `avg_edge=0.842 >= 0.74`, `max_mad=20.93 <= 23.0`, `max_>35=18.78% <= 22.0%`, `maxT=78.4 <= 84.0`, `maxP95T=64.8 <= 73.0`, `maxChroma=0.691% <= 1.50%`, `maxPurp=0.000% <= 0.02%`)
  - Per-timestamp Metal 3 breakdown: `t=4s` (`dL=2.8, mad=15.1, >35=9.9%, dRB=0.054, ssim=0.820, edge=0.847, maxT=66.0, p95T=41.1`), `t=14s` (`dL=5.7, mad=20.9, >35=18.8%, dRB=0.019, ssim=0.714, edge=0.803, maxT=78.4, p95T=58.6`), `t=24s` (`dL=8.0, mad=20.3, >35=16.4%, dRB=0.020, ssim=0.788, edge=0.864, maxT=71.8, p95T=64.8`), `t=34s` (`dL=4.4, mad=16.2, >35=10.9%, dRB=0.037, ssim=0.824, edge=0.853, maxT=74.7, p95T=46.6`).
- **Key Cross-Platform Quality, Simulation & Performance Improvements (Metal 3, DX12, Vulkan 1.3, Physics, Fluids, Ocean, Cloth & Groom)**:
  - **Apple Silicon Hardware HSR + Compute VioGI + -1.2 GB VRAM Cut**: Split zero-discard opaque PBR (`[[early_fragment_tests]]`, DX12 `[earlydepthstencil]`, Vulkan `layout(early_fragment_tests) in;`) from masked/translucent PSOs across all 3 backends; moved `VioGI` RT compositing to compute (`viogi_composite_rt_kernel`) and capped persistent RT scratch at 4 MB, dropping peak Metal 3 VRAM from `6,007 MB` -> `4,801.6 MB` (`209 MB` below baseline `ff08211`) while lifting uncapped FPS from `106.0 -> 188.2 FPS` (`+77.5%`).
  - **Decoupled HW RTGI + Physical Conductor/Dielectric Response**: Stratified 2-candidate antipodal RIS quarter-res diffuse RTGI (`rt_diffuse_gi_kernel` with exact any-hit sun shadows + 3D Surface Cache SH multi-bounce), half-res sharp glossy RT reflections (`0.06 <= rough < 0.35`) & 2-ray IGN sky/cavity AO, zero-double-count conductor handoff (`smoothstep(0.06, 0.35, rough)`) + hue-preserving scalar luma-normalized dielectric GI + physical Schlick-Fresnel specular compositing (exact Raster/Skinned/VisBuf bit-parity verified via `Issue93` & `Issue121`).
  - **Cross-Platform Shading & Simulation Upgrades (Metal 3 / DX12 / Vulkan 1.3 + Shared C++)**: Marschner + Dual-Scattering physical hair/fur BSDF (keratin `F0=0.046`, R/TT/TRT cuticle lobes), 6-octave golden-angle trochoidal water waves + underwater caustics + emerald crest SSS + shoreline foam + physical `F0=0.02` Fresnel, view-dependent foliage SSS; max-variance 1D SAP broadphase + exact 2×2 SPD coupled Müller XPBD Coulomb friction in `VioPhysicsWorld` & `VioArticulatedWorld`; 2nd-order RK2/MacCormack advection + warm-started Red-Black SOR in `FVioFluidSim3D` & GPU fluid compute; 3× packed complex-pair zero-allocation 2D FFTs in `FVioOceanFftSim`; Dynamic Follow-The-Leader (FTL) strand inextensibility in CPU & GPU Groom; over-relaxed Jacobi XPBD + curl wind + Coulomb friction + O(N) spatial-hash self-collision in Cloth; conservative zero-readback offscreen culling for GPU Cloth & Groom (#141); and complete single-precision arithmetic on tightly packed `FVector2f`/`FVector3f`/`FVector4f` (#140).

## Directory Layout

```text
benchmarks/ue5_comparison/
├── README.md
├── reproduce.py          # Cross-platform benchmark & capture orchestrator
├── build_bistro_map.py   # UE map, lighting, and camera_path.json generator
├── render_ue_mrq.py      # Headless UE Movie Render Queue capture runner
└── video/
    ├── render.py         # 1920x1080 60fps side-by-side compositor & audio synth
    └── render.sh         # Portable FFmpeg encode wrapper
```

## Asset Attribution & License

Scene: **Amazon Lumberyard Bistro** — licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**, originally authored by **Amazon.com** and distributed via **NVIDIA ORCA** (`2Retr0/GodotLumberyardBistro` GLB conversion).
