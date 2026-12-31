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
6. Logs a per-second FPS comparison across the full 36-second timeline, runs an automated visual parity gate (`verify_visual_parity` — luminance delta, R/B color balance, dynamic range, SSIM, and Sobel edge correlation across matched timestamps, using OpenCV when installed or NumPy/PIL otherwise), saves `visual_parity_sheet.jpg` + `bench_results.json` + `captures/telemetry_bundle.json`, and runs `video/render.sh` if present in `<video_output_dir>`.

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

Pre-rendered Windows RTX 4070 SUPER comparison video artifact: [`videos/ooo_vs_ue5_bistro.mp4`](../../videos/ooo_vs_ue5_bistro.mp4).

## Reference Results (Windows 11, RTX 4070 SUPER)

Host: `Intel(R) Core(TM) i9-14900F` (`24C / 32T`), `31.85 GB` RAM, `NVIDIA GeForce RTX 4070 SUPER` (`12282 MB`, driver `621.47`), `Unreal Engine 5.9.0`, `1920x1080` offscreen uncapped.

| Metric | Unreal Engine 5.9.0 | ooo-engine (DX12 + CUDA) | Advantage |
|---|---:|---:|---:|
| **Uncapped Avg FPS** | `141.5` | **`146.4`** | **1.03x faster** |
| **Median FPS** | `140.7` | **`150.4`** | **1.07x faster** |
| **1% Low FPS** | `39.3` | **`104.4`** | **2.66x smoother** |
| **Frame Time (Avg / P95)** | `7.07 / 7.69 ms` | **`6.83 / 8.85 ms`** | **1.04x lower avg** |
| **GPU Time (Avg)** | `6.77 ms` | **`4.57 ms`** | **1.48x faster** |
| **Peak RAM RSS** | `6,814.0 MB` | **`852.1 MB`** | **8.00x less RAM** |
| **Peak GPU VRAM** | `3,788.0 MB` | **`1,431.0 MB`** | **2.65x less VRAM** |
| **CPU % (Avg)** | `387.0%` | **`42.5%`** | **9.11x lower CPU** |
| **GPU Power / Temp (Avg)** | `152.3 W / 60.6 C` | **`119.8 W / 55.3 C`** | **1.27x less power** |
| **Threads (Avg)** | `267` | **`42`** | **6.36x fewer** |
| **Fresh Cook / Package Time** | `14.43 s` (`400.53 MB`) | **`2.75 s` (`152.00 MB`)** | **5.25x faster** |
| **Launch to Frame 1** | `10.04 s` | **`3.64 s`** | **2.76x faster** |
| **Engine Disk Footprint** | `31.39 GB` | **`73.09 MB`** | **439.8x smaller** |
| **2160-Frame 1080p60 Capture** | `61.4 s` | **`29.4 s`** | **2.09x faster** |

*Note: UE5 CSV profiler did not emit per-frame draw/triangle columns (`n/a`); `ooo-engine` averaged `499` visible draw calls and `1,180,272` visible triangles/frame (plus Z-quantized 16K VSM, cached CSM, and point-light cubemap shadows).*

### Strict Localized Visual Parity Gate (Matched 4s / 14s / 24s / 34s Frames)

- **Status**: **PASS** (`numpy+pil` backend; OpenCV used automatically when installed; 4×3 diff heatmap sheet saved to `visual_parity_sheet.jpg`)
- **Mean Luminance Delta**: `4.92 / 255` (threshold `<= 6.0`; `1.9` at `t=34s`, `5.4` at `t=4s`)
- **R/B Warmth Ratio Delta**: `0.040` (threshold `<= 0.055`; `0.006` at `t=24s`, `0.043` at `t=34s`)
- **Mean SSIM**: `0.717` (threshold `>= 0.69`; `0.751` at `t=34s`, `0.745` at `t=4s`)
- **Edge Correlation (Sobel)**: `0.786` (threshold `>= 0.74`; `0.812` at `t=14s`, `0.801` at `t=24s`)
- **Max 8×8 Tile RGB Error**: `82.9` (threshold `<= 84.0`)
- **Max P95 8×8 Tile RGB Error**: `70.6` (threshold `<= 73.0`)
- **Max Chroma Outlier %**: `1.43%` (threshold `<= 1.50%`; `0.30%` at `t=34s`, `0.47%` at `t=4s`)
- **Max Purple/Blue Outlier %**: `0.000%` (threshold `<= 0.02%`; catches mis-bound emissive cord/material bugs such as the former `1.31%` purple string-light cord defect)

*Known subtle visual differences vs UE 5.9.0 Lumen HW RT: (1) DXR window/glass reflections shade off-screen hits with per-instance mean albedo rather than full textured surface cache cards, so reflected cobbles/foliage appear smoother; (2) recessed doorways and under-awning valances have slightly deeper shadow contrast; (3) the shaded vertical red awning valance shows a minor saturation/coral shift (`1.43%` chroma outlier peak at `t=14s`); and (4) distant sunlit archway haze is slightly softer in UE 5.9.*

### Feature Parity (Live GPU Passes Only — 75/75 DX12 HLSL Entry Points Wired)

- **Unreal Engine 5.9.0**: DX12 SM6, Lumen GI & Reflections (HW RT), RT Shadows & Skylight, Virtual Shadow Maps, Virtual Textures, Mesh Distance Fields, Epic Scalability.
- **ooo-engine (DX12)**: DX12 SM 6.5 / CUDA Interop, 3-MRT HDR G-buffer (`RGBA16F` hdr_color + `RGBA16F` normal_rough + `RGBA8` sqrt-albedo/metallic for physical albedo-multiplied GI & roughness/metallic Fresnel), exact IEC 61966-2-1 `SRGBToLinear`, inline DXR 1.1 `RayQuery` multi-bounce GI (with linear mean texture albedo per TLAS instance) + half-res sharp DXR specular reflections & 2-ray sky-visibility/cavity AO (`rt_refl_ao_cs` + bilateral/temporal denoiser) + ReSTIR temporal/spatial resampling + 2-pass SVGF temporal & À-Trous denoising ([issue #25](https://github.com/ooovio/ooo-engine/issues/25)), GPU 16K Virtual Shadow Maps (`FVioVirtualShadowMap` with Z-quantized clipmaps, scroll-immune physical tile mask, hardware slope-scaled depth bias & 4096×4096 atlas) + 3D Clustered Forward+ light culling + GPU Meshlet Cull + SM 6.5 Hardware Mesh Shaders + depth-masked 3D Volumetric Clouds ([issue #26](https://github.com/ooovio/ooo-engine/issues/26)), GPU Prefiltered Sky IBL (multi-scattering horizon haze) & GGX BRDF LUT, 3-Cascade CSM + Point Shadows (UE 5.9 `ELightUnits::Unitless` = `16/10000` parity), 5-mip GPU Hi-Z Pyramid, Half-Res GTAO + Contact Shadows + VioGI, 128×72×48 3D Froxel Volumetric Fog, 64-bin GPU Auto-Exposure, 5-pass 3-mip circular Dual-Kawase Bloom pyramid, VioTAA + exact UE 5.9 `ExpandGamut=1.0` / `BlueCorrection=0.6` / `FilmToneMap` ACES Filmic Tonemap, Sparse Brick SDF GI, GPU 3D Navier-Stokes Fluid, and real hardware `ID3D12QueryHeap` per-pass timestamps. Remaining open DX12 parity items: `r.VioVisBuf` ([issue #23](https://github.com/ooovio/ooo-engine/issues/23)) and standalone CUDA/OptiX renderer ([issue #24](https://github.com/ooovio/ooo-engine/issues/24)).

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
