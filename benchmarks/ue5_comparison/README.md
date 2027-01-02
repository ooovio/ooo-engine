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
| **Uncapped Avg FPS** | `141.2` | `209.2` *(`1.48x`)* | **`352.5`** *(`350.1` wall)* | **2.50x faster** |
| **1% Low FPS** | `41.4` | `149.5` *(`3.61x`)* | **`302.8`** | **7.31x smoother** |
| **Frame Time (Avg / P95)** | `7.08 / 7.72 ms` | `4.78 / 5.54 ms` *(`gpu_ms=3.78`)* | **`2.84 / 3.19 ms`** *(`gpu_ms=2.83`)* | **2.49x lower avg** |
| **Per-Second Wins vs UE5** | — | `27/36` | **`36/36`** *(+109.8 to +230.0 FPS)* | — |
| **Peak RAM RSS** | `6,737.1 MB` | `578.6 MB` *(`11.6x` less)* | **`452.6 MB`** | **14.9x less RAM** |
| **Peak GPU VRAM** | `3,755.0 MB` | `1,640.0 MB` *(`2.29x` less)* | **`1,353.0 MB`** | **2.78x less VRAM** |
| **Fresh Cook / Package Time** | `26.57 s` (`400.53 MB`) | **`1.55 s` (`178.9 MB`)** | **`1.55 s` (`178.9 MB`)** | **17.2x faster** |
| **Launch to Frame 1** | `11.02 s` | `2.29 s` *(warm; `6.92 s` cold)* | **`4.02 s`** | **2.74x faster** |
| **Engine Disk Footprint** | `31.43 GB` | **`77.8 MB`** | **`77.8 MB`** | **413.7x smaller** |
| **2160-Frame 1080p60 Capture** | `61.5 s` | `22.0 s` *(`MAD=65.58`, `2.80x`)* | **`19.7 s`** *(`MAD=72.13`)* | **3.12x faster** |

*Note: UE5 CSV profiler did not emit per-frame draw/triangle columns (`n/a`); `ooo-engine` averaged `512` visible draw calls and `1,205,713` visible triangles/frame on DX12 (`cpu_tick_ms=0.02 ms`, `gpu_ms=3.78 ms`) and `501` visible draw calls and `1,183,480` visible triangles/frame on Vulkan 1.3 (`cpu_tick_ms=0.02 ms`, `gpu_ms=2.83 ms`, `100%` GPU utilization). On Vulkan 1.3, 3-slot pipelining, cached descriptors, matrix-cached 2048px CSM, cached/sphere-culled point-light shadow cubemaps, cached host readback memory, lazy offscreen color readback, and draw-state deduplication delivered a **15.2x** uncapped FPS speedup (`23.2 -> 352.5 FPS`) and **5.2x** faster 2160-frame capture (`102.2 s -> 19.7 s`). On DX12 + CUDA, `reproduce.py` now reports honest wall-clock `dt_s` frame cadence (`209.2 FPS` instead of CPU record time); eliminating the hidden post-`t1` `WaitForGpu()` stall in `LastPassTimings()` is tracked in [issue #159](https://github.com/ooovio/ooo-engine/issues/159) and peak VRAM reduction in [issue #156](https://github.com/ooovio/ooo-engine/issues/156).*

### Strict Localized Visual Parity Gate (Matched 4s / 14s / 24s / 34s Frames)

- **Vulkan 1.3 Status**: **PASS (11/11)** (`numpy+pil`; `avg_dL=3.35 <= 6.0`, `avg_dRB=0.022 <= 0.055`, `avg_ssim=0.772 >= 0.69`, `min_ssim=0.678 >= 0.65`, `avg_edge=0.838 >= 0.74`, `max_mad=20.05 <= 23.0`, `max_>35=15.55% <= 22.0%`, `maxT=72.7 <= 84.0`, `maxP95T=58.7 <= 73.0`, `maxChroma=0.439% <= 1.50%`, `maxPurp=0.000% <= 0.02%`)
  - Per-timestamp Vulkan breakdown: `t=4s` (`dL=4.8, mad=14.9, >35=9.7%, dRB=0.024, ssim=0.809, edge=0.841, maxT=60.2, p95T=40.5`), `t=14s` (`dL=1.7, mad=20.1, >35=15.6%, dRB=0.001, ssim=0.678, edge=0.811, maxT=70.0, p95T=58.7`), `t=24s` (`dL=6.3, mad=19.6, >35=15.2%, dRB=0.044, ssim=0.782, edge=0.854, maxT=72.7, p95T=57.2`), `t=34s` (`dL=0.6, mad=14.7, >35=8.8%, dRB=0.018, ssim=0.821, edge=0.847, maxT=54.7, p95T=42.9`).
- **DX12 + CUDA Status**: **7/11 PASS** (`numpy+pil`; `avg_dL=5.77 <= 6.0`, `avg_dRB=0.031 <= 0.055`, `avg_ssim=0.781 >= 0.69`, `min_ssim=0.740 >= 0.65`, `avg_edge=0.841 >= 0.74`, `maxChroma=1.056% <= 1.50%`, `maxPurp=0.004% <= 0.02%`; 4 remaining `t=14.0s` brightness/tile misses tracked in [issue #145](https://github.com/ooovio/ooo-engine/issues/145): `max_mad=23.03 > 23.0`, `max_>35=22.6% > 22.0%`, `maxT=96.0 > 84.0`, `maxP95T=76.3 > 73.0`).
  - Per-timestamp DX12 breakdown: `t=4s` (`dL=7.7, mad=18.8, >35=16.7%, dRB=0.043, ssim=0.794, edge=0.843, maxT=75.5, p95T=64.9`), `t=14s` (`dL=11.0, mad=23.0, >35=22.6%, dRB=0.005, ssim=0.740, edge=0.824, maxT=96.0, p95T=76.3`), `t=24s` (`dL=1.7, mad=20.7, >35=17.3%, dRB=0.038, ssim=0.784, edge=0.849, maxT=63.9, p95T=58.1`), `t=34s` (`dL=2.7, mad=17.8, >35=14.0%, dRB=0.039, ssim=0.806, edge=0.847, maxT=65.9, p95T=57.4`).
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

### Feature Parity (Live GPU Passes Only — 88/88 DX12 HLSL Entry Points Verified via DXC SM 6.5/6.6)

- **Unreal Engine 5.9.0**: DX12 SM6, Lumen GI & Reflections (HW RT), RT Shadows & Skylight, Virtual Shadow Maps, Virtual Textures, Mesh Distance Fields, Epic Scalability.
- **ooo-engine (DX12)**: DX12 SM 6.5 / CUDA Interop, Early-Z `[earlydepthstencil]` opaque PBR split (`pbr_mrt_opaque_ps`) + masked/translucent 3-MRT HDR G-buffer (`RGBA16F` hdr_color + `RGBA16F` normal_rough + `RGBA8` sqrt-albedo/metallic for physical albedo-multiplied GI & roughness/metallic Fresnel), Marschner + Dual-Scattering physical hair/fur BSDF, 6-octave trochoidal water normals + emerald wave-crest SSS + physical `F0=0.02` Fresnel, view-dependent foliage SSS, exact IEC 61966-2-1 `SRGBToLinear`, inline DXR 1.1 `RayQuery` multi-bounce GI (with linear mean texture albedo per TLAS instance) + half-res sharp DXR specular reflections & 2-ray sky-visibility/cavity AO (`rt_refl_ao_cs` + bilateral/temporal denoiser with matte-pixel skip) + ReSTIR temporal/spatial resampling + 2-pass SVGF temporal & À-Trous denoising ([issue #25](https://github.com/ooovio/ooo-engine/issues/25)), GPU 16K Virtual Shadow Maps (`FVioVirtualShadowMap` with Z-quantized clipmaps, scroll-immune physical tile mask, 5-tap penumbra early-out, hardware slope-scaled depth bias & 4096×4096 atlas) + 3D Clustered Forward+ light culling + GPU Meshlet Cull + SM 6.5 Hardware Mesh Shaders + depth-masked 3D Volumetric Clouds ([issue #26](https://github.com/ooovio/ooo-engine/issues/26)), GPU Prefiltered Sky IBL (multi-scattering horizon haze) & GGX BRDF LUT, commutative SplitMix64-cached 3-Cascade CSM (4-tap early-out) & Point Shadows (UE 5.9 `ELightUnits::Unitless` = `16/10000` parity), 5-mip GPU Hi-Z Pyramid, Half-Res GTAO (linear `inv_view_proj` basis + IGN rotation) + shadowed-pixel-skipped Contact Shadows + VioGI, `160×90×64` 3D Froxel Volumetric Fog, 64-bin GPU Auto-Exposure, 5-pass 3-mip circular Dual-Kawase Bloom pyramid, Karis-weighted 5-tap Catmull-Rom VioTAA + anti-ringing CAS + `-0.5` TAA mip bias + exact UE 5.9 `ExpandGamut=1.0` / `BlueCorrection=0.6` / `FilmToneMap` ACES Filmic Tonemap, Sparse Brick SDF GI, RK2/MacCormack GPU 3D Navier-Stokes Fluid, over-relaxed Jacobi GPU XPBD Cloth with curl wind & Coulomb friction, Dynamic FTL GPU Groom Hair, and real hardware `ID3D12QueryHeap` per-pass timestamps. Remaining open DX12 parity items: `r.VioVisBuf` ([issue #23](https://github.com/ooovio/ooo-engine/issues/23)) and standalone CUDA/OptiX renderer ([issue #24](https://github.com/ooovio/ooo-engine/issues/24)).

## Reference Results (macOS, Apple M5 Max)

Host: `Apple M5 Max` (`18C / 18T`), `128.0 GB` unified RAM, `Apple M5 Max` GPU (`Metal 3`, `Darwin 27.3.0`), `Unreal Engine 5.9.0`, `1920x1080` offscreen uncapped.

| Metric | Unreal Engine 5.9.0 (Metal 3) | ooo-engine (Metal 3) | Metal 3 vs UE5 |
|---|---:|---:|---:|
| **Uncapped Avg FPS** | `39.6` | **`193.8`** *(peak `266.5`)* | **4.89x faster** |
| **1% Low FPS** | `10.5` | **`141.7`** | **13.50x smoother** |
| **Frame Time (Avg / P95)** | `25.25 / 45.05 ms` | **`5.16 / 6.30 ms`** | **4.89x lower avg** |
| **Per-Second Wins vs UE5** | — | **`36/36`** *(+121.9 to +173.9 FPS)* | — |
| **Peak RAM RSS** | `3,513.9 MB` | **`414.4 MB`** | **8.48x less RAM** |
| **Peak GPU VRAM** | `11,608.0 MB` *(system unified)* | **`4,979.9 MB`** *(engine alloc peak `731.0 MB`, avg `728.3 MB`)* | **2.33x less unified** |
| **Fresh Cook / Package Time** | `36.74 s` (`711.45 MB`) | **`2.10 s` (`107.04 MB`)** | **17.5x faster** |
| **Launch to Frame 1** | `28.14 s` | **`1.57 s`** | **17.9x faster** |
| **Engine Disk Footprint** | `44.55 GB` | **`53.89 MB`** | **846.5x smaller** |
| **2160-Frame 1080p60 Capture** | `136.9 s` | **`26.8 s`** | **5.11x faster** |

*Note: UE5 CSV profiler did not emit per-frame draw/triangle columns (`n/a`); `ooo-engine` averaged `517` visible draw calls and `1,213,474` visible triangles/frame on Metal 3 (`0.03 ms` CPU tick, `99.9%` GPU utilization, `54.8%` CPU). On macOS unified memory, `Peak GPU VRAM` reports system-wide `IOAccelerator` in-use unified memory (`4,979.9 MB` peak / `4,526.5 MB` avg including host desktop processes); `ooo-engine`'s own tracked GPU allocation (`AllocatedGpuBytes()`) peaked at `731.0 MB` (`728.3 MB` avg).*

### Strict 11-Gate Localized Visual Parity — macOS Metal 3 (Matched 4s / 14s / 24s / 34s Frames)

- **Metal 3 Status**: **PASS** (`numpy+pil`; `avg_dL=3.88 <= 6.0`, `avg_dRB=0.035 <= 0.055`, `avg_ssim=0.796 >= 0.69`, `min_ssim=0.736 >= 0.65`, `avg_edge=0.854 >= 0.74`, `max_mad=19.8 <= 23.0`, `max_>35=16.05% <= 22.0%`, `maxT=74.5 <= 84.0`, `maxP95T=58.0 <= 73.0`, `maxChroma=0.426% <= 1.50%`, `maxPurp=0.006% <= 0.02%`)
  - Per-timestamp Metal 3 breakdown: `t=4s` (`dL=2.7, mad=15.2, >35=9.3%, dRB=0.055, ssim=0.826, edge=0.863, maxT=67.9, p95T=40.6`), `t=14s` (`dL=3.9, mad=19.8, >35=16.1%, dRB=0.012, ssim=0.736, edge=0.826, maxT=74.5, p95T=58.0`), `t=24s` (`dL=7.2, mad=19.2, >35=14.1%, dRB=0.022, ssim=0.794, edge=0.866, maxT=65.7, p95T=55.5`), `t=34s` (`dL=1.7, mad=16.1, >35=10.4%, dRB=0.049, ssim=0.828, edge=0.862, maxT=71.0, p95T=43.0`).
- **Key Cross-Platform Quality, Simulation & Performance Improvements (Metal 3, DX12, Vulkan 1.3, Physics, Fluids, Ocean, Cloth, Groom & Secondary Motion)**:
  - **Bindless Per-Texel RT Hit Shading, RT Soft Area Shadows, ReSTIR DI & Specular/Sky/Refraction Upgrades**: Replaced flat per-instance `mean_albedo` RT shading with bindless per-texel hit shading (`GpuRtInstanceGeom`), added Hardware RT soft area sun shadows + ReSTIR DI unlimited local light RT shadows, Geometric Specular AA (`r.SpecularAA`), Native-Res MetalFX Temporal AA (`r.MetalFX.NativeAA`) / TSR-class `VioTAA`, RT Water/Glass Beer-Lambert Snell IOR `1.333` refraction, Hillaire 2020 GPU-precomputed Sky Atmosphere LUTs (`256×64` Transmittance, `32×32` Multi-Scattering, `32×32×32` Aerial Perspective 3D LUT), and Vulkan 1.3 16× Anisotropy, RGBA8 mipmaps, linear-HDR Karis RGBA16F TAA, and hardware `VkQueryPool` pass timestamps (`#150`).
  - **Studio-Scale `r.VioVisBuf`, Demand-Driven GPU Mip-Feedback Texture Streaming & Async Compute Overlap**: Lifted VisBuf bindless texture tables to `1024` slots across Metal 3 / DX12 / Vulkan 1.3 with per-tile material-class binning, watertight `r.VioVisBuf.ClusterErrorPx` Cluster LOD streaming, LRU pool compaction, and `0.008` MAD (`SSIM=1.000`) parity on Metal 3; added GPU-side top-mip trimming (`TrimTextureTopMips`) and anti-oscillation demand-driven mip residency streaming (`FVioTextureStreamingPool` strictly enforcing `r.Streaming.PoolSizeMB` with smooth DDC/disk promotion); and wired dedicated async compute overlap (`r.AsyncCompute`) alongside expanded GPU-driven indirect draw culling (`r.GpuDriven.IndirectDraw`).
  - **Multigrid 3D Fluids, MLS-MPM Continuum Physics, Two-Way Coupling & Cross-Platform Hardening**: Upgraded `FVioFluidSim3D` to an anisotropic semi-coarsening V-Cycle Geometric Multigrid Poisson solver (up to `128³`, `64³` L2 `483.5×` in `8.55 ms`); added rectilinear MLS-MPM continuum physics (`FVioMpmSolver`: liquid, snow, sand/mud, elastic/tearing solids) and exact reduced-mass zero-allocation two-way Rigid/Articulated/Fluid/Cloth/Groom coupling (`KE_ratio=1.0000`); plus multi-module render-extension preflight & native Metal 3 per-view/depth/skinned hooks (`#87`), shortest-arc camera-cut & `dt`-based eye adaptation (`#143`), strict linear sky intensity scaling (`#147`), groom ribbon `LocalSpace`/`WorldSpace` radius scaling & exact/conservative cross-section bounds (`#151`), zero-extra-ray Low↔Medium RT diffuse-GI continuity (`#152`, `0.04–0.22` display levels), disjoint 256B-aligned Metal BLAS refit scratch batches (`#153`), and empty/invalid TLAS clearing & refraction verification (`#154`).
  - **Apple Silicon Hardware HSR + Compute VioGI + -1.56 GB VRAM Cut**: Split zero-discard opaque PBR (`[[early_fragment_tests]]`, DX12 `[earlydepthstencil]`, Vulkan `layout(early_fragment_tests) in;`) from masked/translucent PSOs across all 3 backends; moved `VioGI` RT compositing to compute (`viogi_composite_rt_kernel`) and capped persistent RT scratch at 4 MB, dropping peak Metal 3 VRAM from `6,007 MB` -> `4,444.0 MB` (`567 MB` below baseline `ff08211`) while lifting uncapped FPS from `106.0 -> 209.8 FPS` (`+97.9%`, `5.30x` UE 5.9.0) and cutting 2160-frame capture time from `51.5 s -> 40.0 s`.
  - **Decoupled HW RTGI + Energy-Conserving Linear Multi-Bounce + Stevens Partial Eye Adaptation**: Stratified 2-candidate antipodal RIS quarter-res diffuse RTGI (`rt_diffuse_gi_kernel` with exact any-hit sun shadows + 3D Surface Cache SH multi-bounce), half-res sharp glossy RT reflections (`0.06 <= rough < 0.35`) & 2-ray IGN sky/cavity AO, pure linear energy-conserving Lambertian dielectric diffuse GI (`(1 - F) * rho * E_i`, zero chroma distortion!) + complementary GGX rough-dielectric microfacet local bounce specular (`smoothstep(0.06, 0.35, rough)`) + zero-double-count conductor handoff + Stevens psychophysical partial eye adaptation (`pow(target_key / avg_luma, 0.72)`) synced across Metal 3, DX12, and Vulkan 1.3 (exact Raster/Skinned/VisBuf `0.00` sRGB bit-parity verified via `Issue93` & `Issue121`).
  - **Cross-Platform Shading & Physics-Simulated Subsystems (Metal 3 / DX12 / Vulkan 1.3 + Shared C++)**: Marschner + Dual-Scattering physical hair/fur BSDF (keratin `F0=0.046`, R/TT/TRT cuticle lobes, including DX12 `pbr_substrate_ps`), 6-octave golden-angle trochoidal water waves + underwater caustics + emerald crest SSS + shoreline foam + physical `F0=0.02` Fresnel, view-dependent foliage SSS; IGN-jittered Henyey-Greenstein + Planck blackbody + internal fire-to-smoke illuminated 3D fluid ray-marching across all 3 backends; deterministic max-variance 1D SAP broadphase + exact 2×2 SPD coupled Müller XPBD Coulomb friction + physical max-restitution bounces & Swept CCD anti-tunneling in `VioPhysicsWorld` & `VioArticulatedWorld`; coupled radial blast explosions (`URadialForceComponent` -> Voronoi `UVioDestructibleComponent` fracture + articulated debris shockwaves + `UVioClothComponent` blast ripples + `FVioFluidSim3D::InjectExplosion` fuel-combustion fireball + `FVioTetSoftBody::ApplyRadialBlastImpulse`); true 2-pass Bounded BFECC + warm-started Red-Black SOR in `FVioFluidSim3D` & exact Taylor trilinear-diffusion cancellation in GPU fluid compute; Nyquist-clean 3× packed complex-pair zero-allocation 2D FFTs in `FVioOceanFftSim`; Dynamic FTL (with pre-collision velocity damping) in CPU & GPU Groom; orthogonal lift + Coulomb friction + zero-allocation flat spatial-hash self-collision (including pinned anchors) in Cloth; zero-alloc volume-preserving Stable Neo-Hookean XPBD soft-body jiggle (`FVioTetSoftBody`) + live `FVioAnimGraphSpringBoneNode` spring-damper jiggle-bone chains; conservative zero-readback offscreen culling (`shadow_only` main-pass skip) for GPU Cloth & Groom (#141); and complete single-precision arithmetic on tightly packed `FVector2f`/`FVector3f`/`FVector4f` (#140).

## Reproducible MCP Visual Capture & RT Tier Pinning

Automatic ray-tracing quality (`r.RayTracing.Quality = -1`) adapts dynamically to host GPU frame times and wall-clock switch cooldowns, so client pacing differences can shift when an `Auto` promotion or demotion happens. Both `render_frame_and_capture` and `capture_sequence` now report a submission-time `ray_tracing` snapshot (`policy`, `requested_tier`, `effective_tier`, `selection_reason`, `acceleration_tier`, `resolution_divisor`, `internal_width`, `internal_height`, `capability_fallback`) alongside `frame_id` and `tick_id` on every captured frame (preserved across backed-up async staging/encode queues without extra GPU synchronization).

For deterministic A/B visual comparisons, pin the ray-tracing tier using either workflow:

1. **Scoped MCP `pin_rt_tier` (recommended)**: Pass `"pin_rt_tier"` (or alias `"rt_quality"`: `"auto"|"off"|"low"|"medium"|"high"` or integer `-1=auto, 0=off, 1=low, 2=medium, 3=high`) and optional `"warmup_frames"` (`0..120`) to `capture_sequence(action="start")` or `render_frame_and_capture`. The tier is pinned **before** history warm-up, capability fallbacks are reported immediately, and prior `r.RayTracing` / `r.RayTracing.Quality` CVars are restored automatically on `finish`, `cancel`, error, or server shutdown.
2. **Session-wide fixed CVar**: Call `console_set_cvar` with `{"name": "r.RayTracing.Quality", "int_val": 1}` (`1=low`, `2=medium`, `3=high`, `0=off`, `-1=auto`) before warming up or capturing.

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
