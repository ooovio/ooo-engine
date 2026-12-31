# macOS Bare-Metal Apple Silicon Metal 3 CI Guide

This guide documents how `ooo-engine` handles virtualized vs. bare-metal Apple Silicon macOS CI runners, how skipped GPU tests are reported explicitly, and how to provision a self-hosted bare-metal Apple Silicon Metal 3 CI runner.

---

## 1. Why GitHub-Hosted `macos-15` Cannot Run Full Metal 3 GPU Tests

Standard GitHub-hosted `macos-15` runners execute inside Apple Virtualization Framework VMs and expose an `Apple Paravirtual device` GPU rather than bare-metal Apple Silicon Metal 3 hardware. Metal 3 hardware-only APIs (`MTLBinaryArchive`, `MTLIndirectCommandBuffer`, hardware ray tracing acceleration structures, mesh shaders, and MetalFX) are not supported on paravirtual VM GPUs.

### Runtime Guard & Feature-Gated Capability Reporting

- `ooovio::ProbeMetalDeviceCapabilities()` (`include/ooovio/rhi.h`, `src/rhi/metal/rhi_metal.mm`) inspects the system default `MTLDevice` without allocating Metal 3-only resources and reports `device_name`, `backend_name`, `available`, `is_paravirtual`, `supports_metal3`, and hardware feature flags.
- `MetalRHIDevice::Initialize()` skips hardware initialization cleanly when a paravirtual VM GPU is detected unless `OOOVIO_ALLOW_PARAVIRTUAL_METAL=1` is explicitly exported.
- When `OOOVIO_ALLOW_PARAVIRTUAL_METAL=1` is forced or a non-Metal-3 device is encountered, Metal 3-only capability queries (`SupportsHardwareRayTracing()`, `SupportsIndirectDraw()`, `SupportsMeshShaders()`, `SupportsTemporalUpscaler()`) cleanly report `false` and `GetCapabilitySummary().backend_name` reports `"Metal 2 (Feature-Gated)"`.

### Explicit `SKIP` Reporting Policy

- Tests that require bare-metal Metal 3 hardware call `OOOVIO_SKIP_TEST("<reason>")`, which records `"outcome": "SKIP"` and a non-empty `"skip_reason"` in `ooovio-tests --json-out <file>` (never silently reporting `"PASS"`).
- `scripts/verify_macos_metal3_lane.py` validates test JSON reports under two strict modes:
  - `--require-baremetal-metal3`: Fails (`exit 1`) if any required Metal 3 GPU test is missing, `SKIP`, or `FAIL`.
  - `--allow-paravirtual-skip`: Allows `SKIP` outcomes on virtualized runners only when `failed == 0` and every skipped test includes a non-empty `skip_reason`.

---

## 2. Provisioning a Self-Hosted Bare-Metal Apple Silicon Runner

The dedicated workflow `.github/workflows/macos-metal3-baremetal.yml` runs automatically on pushes/PRs to `main` once enabled, or on demand via **Actions -> macOS Bare-Metal Apple Silicon Metal 3 CI -> Run workflow**.

### Prerequisites on the Apple Silicon Mac Host

1. **Hardware**: Bare-metal Apple Silicon Mac (M1/M2/M3/M4 family, `arm64`, macOS 13+ recommended).
2. **Xcode & Metal Toolchain**:
   ```sh
   xcode-select --install
   # Optional: install Xcode MetalToolchain component for offline `xcrun metal` validation
   xcodebuild -downloadComponent MetalToolchain
   ```
3. **Build Tools**: `cmake` (optional; workflow falls back to `make -j`) and `python3` (stdlib only).
4. **Verify GPU Locally**:
   ```sh
   system_profiler SPDisplaysDataType | grep -iE "Chipset Model|Metal Support"
   ```
   Confirm `Metal 3` is listed and `Paravirtual` is not present.

### Registering the GitHub Actions Runner

1. In your GitHub repository, navigate to **Settings -> Actions -> Runners -> New self-hosted runner** and select **macOS / ARM64**.
2. Configure the runner with the exact required labels:
   ```sh
   ./config.sh \
     --url https://github.com/ooovio/ooo-engine \
     --token <RUNNER_REGISTRATION_TOKEN> \
     --labels self-hosted,macOS,ARM64,metal3
   ```
3. Start the runner as a LaunchAgent (so it runs inside a GUI/Aqua session with access to `MTLCreateSystemDefaultDevice()`):
   ```sh
   ./svc.sh install
   ./svc.sh start
   ```
4. Enable automatic PR/push execution by setting the repository variable in **Settings -> Secrets and variables -> Actions -> Variables**:
   - Name: `ENABLE_MACOS_BAREMETAL_METAL3`
   - Value: `true`

> **Security Note (Public Repositories)**: Never attach an unisolated self-hosted bare-metal runner directly to untrusted fork pull requests. Restrict automatic execution to protected branches, trusted collaborators, or require maintainer approval before running fork workflows on self-hosted runners.

---

## 3. Running Verification Locally

```sh
# Build and run the Metal 3 CI lane tests with JSON output
make -j
./build/ooovio-tests --json-out build/metal3-test-report.json

# Enforce bare-metal Metal 3 execution (fails if core Metal 3 tests SKIP)
python3 scripts/verify_macos_metal3_lane.py \
  --json build/metal3-test-report.json \
  --require-baremetal-metal3

# Run the verifier's built-in synthetic self-test
python3 scripts/verify_macos_metal3_lane.py --run-self-test
```
