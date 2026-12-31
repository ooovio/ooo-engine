# Clean-Room Redistributable Test Fixtures

All files in this directory are original, minimal, clean-room test fixtures created specifically for `ooo-engine` verification and dedicated to the public domain under **CC0-1.0**.

They require **no external downloads, private sample repositories, or third-party SDKs**, enabling reproducible CI and contributor verification across macOS, Linux, and Windows.

## Fixture Inventory

| Path | Format | Purpose |
| :--- | :--- | :--- |
| `fixtures/sample_box.obj` | Wavefront `.obj` | Minimal 1-meter unit cube (8 vertices, 6 normals, 4 UVs, 12 triangles) for verifying `ooovio::ImportObjFile` and mesh bounds/normals |
| `fixtures/sample_scene.usda` | OpenUSD ASCII (`#usda 1.0`) | Minimal Z-up scene with `Xform`, `Mesh`, `UsdPreviewSurface` material, `DistantLight`, and `Camera` for verifying `ooovio::ImportUsdAsciiFile` and `ooovio::ImportUsdaIntoWorld` |
| `fixtures/sample_project/SampleProject.uproject` | `.uproject` JSON | Minimal project descriptor for verifying `ooovio::InspectUProjectJson`, `ooovio::BootstrapProjectWorld`, and `ooovio::CookDirectoryToPak` |
| `fixtures/sample_project/Config/DefaultEngine.ini` | Engine INI | Minimal project settings companion file for project bootstrap and `.pak` cooking |

## Usage

```sh
# Run fixture import, USD load, .uproject bootstrap, .pak cook, and matrix contract tests
./build/ooovio-tests PlatformMatrix_

# Generate a per-commit JSON + Markdown platform evidence report including fixture digests
python3 scripts/collect_platform_evidence.py \
  --test-bin ./build/ooovio-tests \
  --cli-bin ./build/ooovio \
  --out-json build/platform-evidence.json \
  --out-md build/platform-evidence.md
```
