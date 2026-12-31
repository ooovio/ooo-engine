# Linux Multi-Arch CUDA Validation & Profiling Playbook

This guide documents building, auditing, sanitizing, and profiling `ooo-engine`'s NVIDIA CUDA compute backend (`OOO_ENABLE_CUDA=ON`) across Ampere (`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100`) architectures on Linux.

---

## 1. Multi-Arch `nvcc` Build & PTXAS Spill Audit

```sh
# Build across sm_86, sm_89, sm_90, sm_100 with --ptxas-options=-v spill auditing
./scripts/build_cuda_linux.sh --archs "86;89;90;100" --audit-ptxas
```

`scripts/audit_cuda_ptxas.py` parses `build_cuda/ptxas_audit.log` and enforces:
- `0 bytes spill stores` and `0 bytes spill loads` across all compiled `.cu` kernels (`skinning_morph.cu`, `mesh_normals.cu`, `bvh_query.cu`, `meshlet_cull.cu`, `cuda_direct_render.cu`).
- Register count within the configured ceiling (`--max-registers 128` by default).

Verified multi-arch Docker `--gpus all` run (`nvidia/cuda:13.0.0-devel-ubuntu24.04`, GCC 13.3.0, CUDA 13.0.48, RTX 4070 SUPER):
- `96` kernel compilation records parsed (`24` kernels each for `sm_86`, `sm_89`, `sm_90`, `sm_100`) — `PTXAS_AUDIT_OK`.
- `0B` spill stores / `0B` spill loads on all four architectures; max registers `72` (`sm_86`/`sm_89`/`sm_90`) and `80` (`sm_100`).

Verified bare-metal Linux run (`Ubuntu 24.04.5 LTS x64`, `NVIDIA L4 24GB sm_89`, driver `580.196.11`, GCC `13.3.0`, CUDA `13.0.88`):
- `96` kernel compilation records parsed (`24` kernels each for `sm_86`, `sm_89`, `sm_90`, `sm_100`) — `PTXAS_AUDIT_OK`.
- `0B` spill stores / `0B` spill loads across all four architectures; max registers `72` (`sm_86`/`sm_89`/`sm_90`) and `80` (`sm_100`), both in `cuda_pbr_shade_kernel`.

Run the standalone parser self-test on any host:
```sh
python3 scripts/audit_cuda_ptxas.py --run-self-test
```

---

## 2. NVIDIA `compute-sanitizer` (`memcheck` & `racecheck`)

```sh
./scripts/build_cuda_linux.sh --archs "86;89;90;100" --audit-ptxas --run-sanitizer
```

`--run-sanitizer` runs `memcheck` and `racecheck` across `Issue20_`, `Issue16_`, and `P4_`:
- Verified on RTX 4070 SUPER (`compute-sanitizer` v2025.3.0.0): `0` errors / `0` hazards.
- Verified on bare-metal Linux (`Ubuntu 24.04.5 LTS x64`, `NVIDIA L4 24GB sm_89`, driver `580.196.11`, CUDA `13.0.88`, `compute-sanitizer` v2025.3.1.0):
  - `Issue20_` (`2/2` passed): `memcheck` `0 errors`, `racecheck` `0 hazards displayed (0 errors, 0 warnings)`.
  - `Issue16_` (`3/3` passed): `memcheck` `0 errors`, `racecheck` `0 hazards displayed (0 errors, 0 warnings)`.
  - `P4_` (`2/2` passed): `memcheck` `0 errors`, `racecheck` `0 hazards displayed (0 errors, 0 warnings)`.

Or run manually against any filtered test suite:
```sh
compute-sanitizer --tool memcheck --error-exitcode 1 ./build_cuda/ooo-tests P4_
compute-sanitizer --tool racecheck --error-exitcode 1 ./build_cuda/ooo-tests P4_
```

---

## 3. Linux Vulkan 1.3 ↔ CUDA Zero-Copy Interop (`VK_KHR_external_memory_fd`)

- `src/rhi/cuda/rhi_cuda.cpp` supports importing Linux POSIX opaque file descriptors via `ECudaExternalHandleType::OpaqueFd` (`cudaExternalMemoryHandleTypeOpaqueFd` and `cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd`).
- `src/rhi/vulkan/rhi_vulkan.cpp` (`VerifyVulkanCudaExternalInterop`) exports Linux POSIX opaque fds via `VK_KHR_external_memory_fd` (`vkGetMemoryFdKHR`) and `VK_KHR_external_semaphore_fd` (`vkGetSemaphoreFdKHR`) with proper fd ownership transfer to CUDA on import.
- Run `Issue20_CudaKernelSuiteParityAndOpaqueFdContract` to verify kernel C-ABI parity, external memory/semaphore import lifecycle, and `< 1e-4` numerical parity against `CpuReferenceSkinAndMorph`.
- Bare-metal Linux Vulkan+CUDA interop requires a native Linux NVIDIA Vulkan ICD (`nvidia_icd.json`); WSL2 exposes CUDA (`libcuda.so.1`) via `/dev/dxg` but does not ship a native Linux NVIDIA Vulkan ICD.
- Verified on bare-metal Linux (`Ubuntu 24.04.5 LTS x64`, `NVIDIA L4 24GB sm_89`, driver `580.196.11`, Vulkan `1.4.312`, CUDA `13.0.88`):
  - `Issue20_CudaKernelSuiteParityAndOpaqueFdContract`: `PASS`
  - `Issue20_LinuxLiveVulkanCudaOpaqueFdInterop`: `PASS` (`vk=NVIDIA L4 cuda=NVIDIA L4 max_err=0.000000`)
  - `CudaDirectRender_PbrShadowVisBufReadbackAndPng`: `PASS` (`1280x720`, `avg=3.52ms/frame`, `last_gpu=2.627ms`, `fps=284.1`)

---

## 4. Nsight Systems (`nsys`) & Nsight Compute (`ncu`) Profiling (`1080p` / `4K`)

```sh
# End-to-end timeline capture (1920x1080 & 3840x2160)
nsys profile -o build_cuda/ooo_1080p --trace=cuda,vulkan,nvtx \
  ./build_cuda/ooo run /path/to/Project.uproject --headless --rhi vulkan --width 1920 --height 1080 --max-frames 300

nsys profile -o build_cuda/ooo_4k --trace=cuda,vulkan,nvtx \
  ./build_cuda/ooo run /path/to/Project.uproject --headless --rhi vulkan --width 3840 --height 2160 --max-frames 120

# Per-kernel occupancy and memory throughput audit (`ncu` ships with the CUDA toolkit; `nsys` requires the Nsight Systems package when not bundled in base CUDA container images)
ncu --set full -o build_cuda/ooo_kernels ./build_cuda/ooo-tests Issue16_LiveCudaGraph5StageReplayAnd1080p4kProfile
```

Note: `P4_` validates structural and CPU-reference parity without launching live CUDA kernels, so running `ncu` on `P4_` reports `No kernels were profiled`. Target `Issue16_LiveCudaGraph5StageReplayAnd1080p4kProfile` (or another live CUDA test) to collect hardware counters.

### Verified Bare-Metal Linux Profiling (`NVIDIA L4 24GB sm_89`, driver `580.196.11`, CUDA `13.0.88`)

#### `Issue16_LiveCudaGraph5StageReplayAnd1080p4kProfile` & Nsight Systems (`nsys` 2025.3.2)

| Run | 5-Stage Graph Replay | `1920x1080` | `3840x2160` | Max Parity Error |
| --- | --- | --- | --- | --- |
| Release standalone | `avg_replay=0.112ms` | `6.191ms` (`161.5 FPS`), `last_gpu=4.325ms` | `31.108ms` (`32.1 FPS`), `last_gpu=23.941ms` | `skin=0.00e+00`, `bvh=0.00e+00`, `cloth=0.00e+00`, `gi=1.49e-08` |
| Under `nsys` | `avg_replay=0.154ms` | `6.272ms` (`159.4 FPS`), `last_gpu=4.349ms` | `31.364ms` (`31.9 FPS`), `last_gpu=24.042ms` | `skin=0.00e+00`, `bvh=0.00e+00`, `cloth=0.00e+00`, `gi=1.49e-08` |

`nsys` GPU kernel time summary (`cuda_gpu_kern_sum`, 22 instances each):
- `cuda_visbuf_large_tri_kernel`: `93.9%` (`avg 13.297 ms`, total `292.53 ms`)
- `cuda_pbr_shade_kernel`: `5.2%` (`avg 0.741 ms`, total `16.30 ms`)
- `cuda_visbuf_clear_kernel`: `0.8%` (`avg 0.109 ms`, total `2.41 ms`)
- `cuda_shadow_clear_kernel` (`4.99 us`), `cuda_visbuf_raster_kernel` (`3.72 us`), `cuda_shadow_raster_kernel` (`2.11 us`): `<0.1%` each

`nsys` GPU memory summary (`cuda_gpu_mem_size_sum` / `cuda_gpu_mem_time_sum`):
- `Device-to-Host`: `456.340 MB` (`102` ops, `99.8%` of transfer time, `92.68 ms`)
- `Host-to-Device`: `0.420 MB` (`208` ops, `0.1%`, `0.12 ms`)
- `memset`: `0.050 MB` (`60` ops, `0.0%`, `0.03 ms`)

#### Nsight Compute (`ncu`) Simulation Kernels (`CC 8.9`, 15 profiled launches)

| Kernel | Launch Grid x Block | Regs / Thread | Active Warps (`%`) | DRAM Throughput (`%`) |
| --- | --- | --- | --- | --- |
| `skin_and_morph_cuda_kernel` | `(1,1,1)x(256,1,1)` | `56` | `16.24%–16.27%` | `1.53%–1.69%` |
| `accum_tri_normals_kernel` | `(2,1,1)x(256,1,1)` | `28` | `13.59%–13.76%` | `1.22%–1.23%` |
| `normalize_verts_kernel` | `(1,1,1)x(256,1,1)` | `25` | `15.95%–16.00%` | `1.15%–1.29%` |
| `bvh_refit_cuda_kernel` | `(1,1,1)x(64,1,1)` | `40` | `2.77%–2.78%` | `0.37%–0.50%` |
| `xpbd_cloth_step_cuda_kernel` | `(1,1,1)x(64,1,1)` | `24` | `2.98%–2.99%` | `0.30%` |
| `sdf_gi_probe_trace_cuda_kernel_ex` | `(1,1,1)x(64,1,1)` | `60` | `2.14%` | `0.15%–0.18%` |

Low occupancy and DRAM percentages reflect the compact unit-test launch grids (`1–2` thread blocks), not saturated production workloads.

---

## 5. Self-Hosted Linux CUDA CI Runner

`.github/workflows/linux-cuda-gpu.yml` targets `[self-hosted, linux, X64, cuda]` and is gated by `workflow_dispatch` or repository variable `ENABLE_LINUX_CUDA_GPU=true`.
