# Linux Desktop Vulkan 1.3, WSI, and PipeWire/PulseAudio/ALSA Guide

This guide documents `ooo-engine`'s Linux WSI Vulkan 1.3 surface dispatch, zero-dependency `dlopen` audio output, and self-hosted native Linux Vulkan 1.3 GPU validation workflow.

---

## 1. Vulkan 1.3 Linux WSI Surface Dispatch (`VK_KHR_wayland_surface` / `VK_KHR_xlib_surface`)

- `include/ooovio/window.h` defines the portable `ooovio::LinuxNativeWindowHandle` descriptor (`magic = 0x4C575349`, `ELinuxDisplayBackend::{Headless, Wayland, Xlib}`, `display`, `surface`, `x11_window`).
- `src/rhi/vulkan/rhi_vulkan.cpp` selects strictly Linux-native instance extensions (`VK_KHR_surface` + `VK_KHR_wayland_surface` or `VK_KHR_xlib_surface`) rather than macOS-only `VK_KHR_portability_enumeration` / `VK_EXT_metal_surface`, and creates the presentation surface via `ooovio::CreateLinuxVulkanSurface(...)`.
- Because `VulkanRHIDevice` loads `libvulkan.so.1` and WSI entry points dynamically (`dlopen` + `vkGetInstanceProcAddr`), no Wayland or X11 development headers are required for headless Linux CI builds.

> **Follow-up**: Full `dlopen`-based Wayland (`libwayland-client.so.0` + `xdg-shell`) and X11 (`libX11.so.6`) event-loop/input wiring inside `src/rhi/linux/window_linux.cpp` is sequenced immediately after PR #29 merges to avoid file conflicts.

---

## 2. Zero-Dependency 48 kHz Linux Audio (`PipeWire` / `PulseAudio` / `ALSA`)

`src/audio/audio_engine.cpp` implements native 48 kHz stereo float32 playback on Linux via runtime `dlopen` (requiring no extra `-dev` packages or linker flags on headless Linux CI):

1. **Primary (`libpulse-simple.so.0`)**: Works natively with both **PipeWire** (via `pipewire-pulse`, default on Ubuntu 24.04 / Fedora / Arch / SteamOS) and **PulseAudio**, streaming 512-frame 48 kHz stereo float32 blocks (`~21 ms` target buffer).
2. **Fallback (`libasound.so.2`)**: Opens ALSA `"default"` PCM playback at 48 kHz `SND_PCM_FORMAT_FLOAT_LE` with 30 ms latency and automatic xrun recovery (`snd_pcm_recover`).
3. **Headless Behavior**: On headless servers/CI without an active audio daemon or sound device, `StartOutputDevice()` returns `false` cleanly while deterministic offline mixing (`AudioEngine::MixBlock`) remains fully functional.

---

## 3. Native Linux Vulkan 1.3 GPU CI Runner Setup

`.github/workflows/linux-vulkan-gpu.yml` targets `[self-hosted, linux, X64, vulkan]` and is gated by `workflow_dispatch` or `vars.ENABLE_LINUX_VULKAN_GPU == 'true'`.

### Recommended Driver Stacks
- **NVIDIA**: Proprietary Vulkan 1.3 driver (`nvidia-driver-550+`, `vulkan-tools`, `glslang-tools`)
- **AMD**: Mesa RADV (`mesa-vulkan-drivers`, `vulkan-tools`, `glslang-tools`)
- **Intel**: Mesa ANV (`mesa-vulkan-drivers`, `vulkan-tools`, `glslang-tools`)

### Local Verification

```sh
make validate-vulkan-shaders
cmake -B build_vk -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build build_vk -j
./build_vk/ooovio-tests --json-out build/linux-vulkan-report.json
python3 scripts/verify_linux_vulkan_lane.py \
  --json build/linux-vulkan-report.json \
  --require-hardware-vulkan
```
