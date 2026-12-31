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

Run the standalone parser self-test on any host:
```sh
python3 scripts/audit_cuda_ptxas.py --run-self-test
```

---

## 2. NVIDIA `compute-sanitizer` (`memcheck` & `racecheck`)

```sh
./scripts/build_cuda_linux.sh --archs "86;89;90;100" --audit-ptxas --run-sanitizer
```

`--run-sanitizer` runs `memcheck` and `racecheck` across `Issue20_`, `Issue16_`, and `P4_` (verified `0` errors / `0` hazards on RTX 4070 SUPER with `compute-sanitizer` v2025.3.0.0).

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

---

## 4. Nsight Systems (`nsys`) & Nsight Compute (`ncu`) Profiling (`1080p` / `4K`)

```sh
# End-to-end timeline capture (1920x1080 & 3840x2160)
nsys profile -o build_cuda/ooo_1080p --trace=cuda,vulkan,nvtx \
  ./build_cuda/ooo run /path/to/Project.uproject --headless --rhi vulkan --width 1920 --height 1080 --max-frames 300

nsys profile -o build_cuda/ooo_4k --trace=cuda,vulkan,nvtx \
  ./build_cuda/ooo run /path/to/Project.uproject --headless --rhi vulkan --width 3840 --height 2160 --max-frames 120

# Per-kernel occupancy and memory throughput audit (`ncu` ships with the CUDA toolkit; `nsys` requires the Nsight Systems package when not bundled in base CUDA container images)
ncu --set full -o build_cuda/ooo_kernels ./build_cuda/ooo-tests P4_
```

---

## 5. Self-Hosted Linux CUDA CI Runner

`.github/workflows/linux-cuda-gpu.yml` targets `[self-hosted, linux, X64, cuda]` and is gated by `workflow_dispatch` or repository variable `ENABLE_LINUX_CUDA_GPU=true`.
