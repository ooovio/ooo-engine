#Requires -Version 5.1
<#
.SYNOPSIS
    Cross-platform Windows 10/11 x64 DirectX 12 (D3D12 + HLSL SM 6.x) CI build & validation script for ooo-engine.
.DESCRIPTION
    Configures CMake with MSVC or Clang-CL linking d3d12, dxgi, and d3dcompiler,
    builds the `ooovio` engine library/CLI and `ooovio-tests`, runs `.\build\Release\ooovio.exe test`,
    and validates all HLSL SM 6.x entry points with `dxc.exe` when available.
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build",
    [ValidateSet("Release", "Debug", "RelWithDebInfo")]
    [string]$Config = "Release",
    [ValidateSet("msvc", "clang-cl")]
    [string]$Toolchain = "msvc",
    [switch]$EnableCuda,
    [switch]$SkipTests,
    [switch]$SkipDxc
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

try {
    Write-Host "=== ooo-engine DirectX 12 Win64 Build ===" -ForegroundColor Cyan
    Write-Host "Repo Root : $RepoRoot"
    Write-Host "Build Dir : $BuildDir"
    Write-Host "Config    : $Config"
    Write-Host "Toolchain : $Toolchain"

    $cmakeCmd = Get-Command cmake -ErrorAction SilentlyContinue
    $cmakeExe = if ($cmakeCmd) { $cmakeCmd.Source } elseif (Test-Path "C:\Program Files\CMake\bin\cmake.exe") { "C:\Program Files\CMake\bin\cmake.exe" } else { $null }
    if (-not $cmakeExe) {
        throw "CMake was not found on PATH or standard install path. Install CMake 3.22+ and retry."
    }

    $cudaVal = if ($EnableCuda) { "ON" } else { "OFF" }
    $cmakeArgs = @(
        "-S", $RepoRoot,
        "-B", $BuildDir,
        "-A", "x64",
        "-DOOOVIO_ENABLE_CUDA=$cudaVal"
    )

    $vcpkgToolchain = $null
    foreach ($cand in @(
        $(if ($env:VCPKG_INSTALLATION_ROOT) { Join-Path $env:VCPKG_INSTALLATION_ROOT "scripts\buildsystems\vcpkg.cmake" }),
        $(if ($env:VCPKG_ROOT) { Join-Path $env:VCPKG_ROOT "scripts\buildsystems\vcpkg.cmake" }),
        "C:\vcpkg\scripts\buildsystems\vcpkg.cmake"
    )) {
        if ($cand -and (Test-Path $cand -ErrorAction SilentlyContinue)) { $vcpkgToolchain = $cand; break }
    }
    if ($vcpkgToolchain) {
        Write-Host "Using vcpkg toolchain: $vcpkgToolchain"
        $cmakeArgs += @("-DCMAKE_TOOLCHAIN_FILE=$vcpkgToolchain")
    }

    if ($Toolchain -eq "clang-cl") {
        $cmakeArgs += @("-T", "ClangCL")
    }

    Write-Host "`n[1/4] Configuring CMake (DirectX 12: d3d12, dxgi, d3dcompiler)..." -ForegroundColor Yellow
    & $cmakeExe @cmakeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "CMake configuration failed with exit code $LASTEXITCODE"
    }

    Write-Host "`n[2/4] Building targets: ooovio, ooovio-cli, ooovio-tests..." -ForegroundColor Yellow
    & $cmakeExe --build $BuildDir --config $Config --target ooovio ooovio-cli ooovio-tests --parallel
    if ($LASTEXITCODE -ne 0) {
        throw "Build failed with exit code $LASTEXITCODE"
    }

    if (-not $SkipTests) {
        Write-Host "`n[3/4] Running test suite..." -ForegroundColor Yellow
        $cliExe = Join-Path $BuildDir (Join-Path $Config "ooovio.exe")
        if (-not (Test-Path $cliExe)) {
            throw "Expected CLI executable not found at $cliExe"
        }
        & $cliExe test
        if ($LASTEXITCODE -ne 0) {
            throw "ooovio.exe test failed with exit code $LASTEXITCODE"
        }

        $unitTestsExe = Join-Path $BuildDir (Join-Path $Config "ooovio-tests.exe")
        if (Test-Path $unitTestsExe) {
            & $unitTestsExe
            if ($LASTEXITCODE -ne 0) {
                throw "ooovio-tests.exe failed with exit code $LASTEXITCODE"
            }
        }
    } else {
        Write-Host "`n[3/4] Skipping test execution (-SkipTests)." -ForegroundColor DarkYellow
    }

    if (-not $SkipDxc) {
        Write-Host "`n[4/4] Validating DirectX 12 HLSL SM 6.x shaders with dxc.exe..." -ForegroundColor Yellow
        $dxcCmd = Get-Command dxc.exe -ErrorAction SilentlyContinue
        $dxcPath = if ($dxcCmd) { $dxcCmd.Source } else { $null }
        if (-not $dxcPath) {
            $sdkCandidates = Get-ChildItem -Path "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\dxc.exe" -ErrorAction SilentlyContinue |
                Sort-Object FullName -Descending
            if ($sdkCandidates) {
                $dxcPath = $sdkCandidates[0].FullName
            }
        }

        if ($dxcPath) {
            $hlslFile = Join-Path $RepoRoot "src\rhi\dx12\shaders\ooovio_dx12.hlsl"
            Write-Host "Using DXC : $dxcPath"
            $shaderChecks = @(
                @{ Entry = "auto_exposure_adapt_cs";       Profile = "cs_6_5" },
                @{ Entry = "auto_exposure_histogram_cs";   Profile = "cs_6_5" },
                @{ Entry = "bake_sky_cubemap_mip0_cs";     Profile = "cs_6_5" },
                @{ Entry = "bloom_down_ps";                Profile = "ps_6_5" },
                @{ Entry = "bloom_up_ps";                  Profile = "ps_6_5" },
                @{ Entry = "bloom_threshold_ps";           Profile = "ps_6_5" },
                @{ Entry = "cloth_apply_cs";               Profile = "cs_6_5" },
                @{ Entry = "cloth_predict_cs";             Profile = "cs_6_5" },
                @{ Entry = "cloth_solve_cs";               Profile = "cs_6_5" },
                @{ Entry = "clouds_3d_ps";                 Profile = "ps_6_5" },
                @{ Entry = "clustered_light_cull_cs";      Profile = "cs_6_5" },
                @{ Entry = "decal_ps";                     Profile = "ps_6_5" },
                @{ Entry = "fluid3d_advect_cs";            Profile = "cs_6_5" },
                @{ Entry = "fluid3d_composite_ps";         Profile = "ps_6_5" },
                @{ Entry = "fluid3d_divergence_cs";        Profile = "cs_6_5" },
                @{ Entry = "fluid3d_inject_cs";            Profile = "cs_6_5" },
                @{ Entry = "fluid3d_jacobi_cs";            Profile = "cs_6_5" },
                @{ Entry = "fluid3d_project_cs";           Profile = "cs_6_5" },
                @{ Entry = "gbuffer_contact_sheet_cs";     Profile = "cs_6_5" },
                @{ Entry = "generate_brdf_lut_cs";         Profile = "cs_6_5" },
                @{ Entry = "gtao_blur_ps";                 Profile = "ps_6_5" },
                @{ Entry = "gtao_ps";                      Profile = "ps_6_5" },
                @{ Entry = "hair_sim_cs";                  Profile = "cs_6_5" },
                @{ Entry = "hiz_build_mip0_cs";            Profile = "cs_6_5" },
                @{ Entry = "hiz_downsample_cs";            Profile = "cs_6_5" },
                @{ Entry = "hud_ps";                       Profile = "ps_6_5" },
                @{ Entry = "hud_vs";                       Profile = "vs_6_5" },
                @{ Entry = "indirect_cull_cs";             Profile = "cs_6_5" },
                @{ Entry = "meshlet_as";                   Profile = "as_6_5" },
                @{ Entry = "meshlet_cull_cs";              Profile = "cs_6_5" },
                @{ Entry = "meshlet_ms";                   Profile = "ms_6_5" },
                @{ Entry = "ocean_fft_final_cs";           Profile = "cs_6_5" },
                @{ Entry = "ocean_fft_pass_cs";            Profile = "cs_6_5" },
                @{ Entry = "ocean_fft_spectrum_cs";        Profile = "cs_6_5" },
                @{ Entry = "ocean_wave_cs";                Profile = "cs_6_5" },
                @{ Entry = "particle_billboard_ps";        Profile = "ps_6_5" },
                @{ Entry = "particle_billboard_vs";        Profile = "vs_6_5" },
                @{ Entry = "particle_sim_cs";              Profile = "cs_6_5" },
                @{ Entry = "pbr_instanced_vs";             Profile = "vs_6_5" },
                @{ Entry = "pbr_mrt_ps";                   Profile = "ps_6_5" },
                @{ Entry = "pbr_ps";                       Profile = "ps_6_5" },
                @{ Entry = "pbr_substrate_ps";             Profile = "ps_6_5" },
                @{ Entry = "pbr_vs";                       Profile = "vs_6_5" },
                @{ Entry = "pbr_wpo_vs";                   Profile = "vs_6_5" },
                @{ Entry = "pick_vel_mrt_ps";              Profile = "ps_6_5" },
                @{ Entry = "point_shadow_masked_vs";       Profile = "vs_6_5" },
                @{ Entry = "point_shadow_vs";              Profile = "vs_6_5" },
                @{ Entry = "prefilter_ibl_cubemap_cs";     Profile = "cs_6_5" },
                @{ Entry = "rt_multi_bounce_gi_cs";        Profile = "cs_6_5" },
                @{ Entry = "rt_refl_ao_cs";                Profile = "cs_6_5" },
                @{ Entry = "rt_refl_ao_denoise_cs";        Profile = "cs_6_5" },
                @{ Entry = "rt_restir_spatial_cs";         Profile = "cs_6_5" },
                @{ Entry = "rt_restir_temporal_cs";        Profile = "cs_6_5" },
                @{ Entry = "rt_shadows_reflections_gi_cs"; Profile = "cs_6_5" },
                @{ Entry = "rt_svgf_atrous_cs";            Profile = "cs_6_5" },
                @{ Entry = "rt_svgf_temporal_cs";          Profile = "cs_6_5" },
                @{ Entry = "sdf_gi_probe_trace_cs";        Profile = "cs_6_5" },
                @{ Entry = "shadow_masked_ps";             Profile = "ps_6_5" },
                @{ Entry = "shadow_masked_vs";             Profile = "vs_6_5" },
                @{ Entry = "shadow_vs";                    Profile = "vs_6_5" },
                @{ Entry = "skin_and_morph_cs";            Profile = "cs_6_5" },
                @{ Entry = "sky_atmosphere_mrt_ps";        Profile = "ps_6_5" },
                @{ Entry = "sky_atmosphere_ps";            Profile = "ps_6_5" },
                @{ Entry = "sky_atmosphere_vs";            Profile = "vs_6_5" },
                @{ Entry = "sparse_gi_atrous_cs";          Profile = "cs_6_5" },
                @{ Entry = "sparse_sdf_gi_cs";             Profile = "cs_6_5" },
                @{ Entry = "taa_tonemap_mrt_ps";           Profile = "ps_6_5" },
                @{ Entry = "viogi_composite_ps";           Profile = "ps_6_5" },
                @{ Entry = "visbuf_build_tasks_cs";        Profile = "cs_6_5" },
                @{ Entry = "visbuf_classify_cs";           Profile = "cs_6_5" },
                @{ Entry = "visbuf_clear_cs";              Profile = "cs_6_5" },
                @{ Entry = "visbuf_shade_cs";              Profile = "cs_6_5" },
                @{ Entry = "visbuf_shade_sm66_cs";         Profile = "cs_6_6" },
                @{ Entry = "visbuf_sw_raster_cs";          Profile = "cs_6_5" },
                @{ Entry = "visbuf_sw_raster_sm66_cs";     Profile = "cs_6_6" },
                @{ Entry = "volumetric_fog_inject_cs";     Profile = "cs_6_5" },
                @{ Entry = "volumetric_fog_integrate_cs";  Profile = "cs_6_5" },
                @{ Entry = "vsm_mark_pages_cs";            Profile = "cs_6_5" }
            )

            $tmpOut = Join-Path $BuildDir "dxc_validate.dxil"
            foreach ($chk in $shaderChecks) {
                & $dxcPath -T $chk.Profile -E $chk.Entry -Fo $tmpOut -WX $hlslFile
                if ($LASTEXITCODE -ne 0) {
                    throw "DXC validation failed for entry '$($chk.Entry)' ($($chk.Profile))"
                }
            }
            if (Test-Path $tmpOut) { Remove-Item $tmpOut -Force }
            Write-Host "Validated $($shaderChecks.Count) HLSL SM 6.5/6.6 entry points with 0 errors/warnings." -ForegroundColor Green
        } else {
            Write-Host "dxc.exe not found in PATH or Windows 10/11 SDK; skipping offline DXIL compile check." -ForegroundColor DarkYellow
        }
    }

    Write-Host "`nDirectX 12 Win64 build & validation completed successfully." -ForegroundColor Green
}
finally {
    Pop-Location
}
