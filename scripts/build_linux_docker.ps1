<#
.SYNOPSIS
    Ephemeral, zero-password Linux build & test runner via Docker Desktop.
.DESCRIPTION
    Builds the public Ubuntu 24.04 toolchain stage from Dockerfile.linux, mounts the
    repository read/write into /workspace inside an ephemeral (--rm --init) container,
    validates all 46 live Vulkan 1.3 GLSL stages, compiles Release with CMake+Clang+Ninja,
    runs ooo-tests, and runs the 120-tool headless MCP smoke test.
#>
[CmdletBinding()]
param(
    [string]$Filter = "",
    [switch]$SkipTests,
    [switch]$SkipShaders,
    [switch]$KeepArtifacts,
    [switch]$Cleanup,
    [switch]$Shell,
    [string]$Platform = "linux/amd64"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$imageName = "ooo-engine-linux-toolchain"

$dockerCmd = Get-Command docker -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $dockerCmd -and (Test-Path "C:\Program Files\Docker\Docker\resources\bin\docker.exe")) {
    $dockerCmd = "C:\Program Files\Docker\Docker\resources\bin\docker.exe"
}
if (-not $dockerCmd) {
    Write-Error "Docker CLI not found on PATH or at 'C:\Program Files\Docker\Docker\resources\bin\docker.exe'. Install Docker Desktop first."
    exit 1
}
$dockerBinDir = Split-Path $dockerCmd -Parent
if ($env:PATH -notlike "*$dockerBinDir*") {
    $env:PATH = "$dockerBinDir;$env:PATH"
}

$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $dockerCmd info --format '{{.ServerVersion}}' 2>$null | Out-Null
$infoRc = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($infoRc -ne 0) {
    Write-Error "Docker daemon is not running or unreachable. Start Docker Desktop and wait until it is ready."
    exit 1
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$dockerfile = Join-Path $repoRoot "Dockerfile.linux"

$platformArgs = @()
if ($Platform) {
    $platformArgs = @("--platform", $Platform)
}

try {
    Write-Host "[docker-linux] Building toolchain stage image '$imageName' (no passwords, public ubuntu:24.04)..." -ForegroundColor Cyan
    & $dockerCmd build @platformArgs --target toolchain -f $dockerfile -t $imageName $repoRoot
    if ($LASTEXITCODE -ne 0) {
        throw "docker build failed with exit code $LASTEXITCODE"
    }

    if ($Shell) {
        Write-Host "[docker-linux] Starting ephemeral shell in /workspace (container removed on exit)..." -ForegroundColor Cyan
        & $dockerCmd run --rm --init -it @platformArgs -v "${repoRoot}:/workspace" -w /workspace $imageName bash
        exit $LASTEXITCODE
    }

    $buildDir = if ($KeepArtifacts) { "/workspace/build_linux_docker" } else { "/tmp/build_linux" }
    $skipShadersInt = if ($SkipShaders) { "1" } else { "0" }
    $skipTestsInt = if ($SkipTests) { "1" } else { "0" }

    # Always join with LF only and base64-encode so PowerShell 5.1 arg quoting/CRLF never breaks bash.
    $innerLines = @(
        'set -euo pipefail'
        'cd /workspace'
        'export OOO_ENGINE_ROOT=/workspace'
        'BUILD_DIR="${1:-/tmp/build_linux}"'
        'SKIP_SHADERS="${2:-0}"'
        'SKIP_TESTS="${3:-0}"'
        'FILTER="${4:-}"'
        'if [ "$SKIP_SHADERS" -eq 0 ]; then'
        '  echo "[docker-linux] Validating live Vulkan 1.3 GLSL stages..."'
        '  python3 -u -c ''import re, subprocess, sys'
        'src = open("src/rhi/vulkan/shaders/ooo_vulkan.glsl").read()'
        'stages = sorted(set(re.findall(r"OOO_STAGE_LIVE_[A-Z0-9_]+", src)))'
        'failed = []'
        'for st in stages:'
        '    kind = "vert" if st.endswith("_VS") else ("frag" if st.endswith("_FS") else ("task" if st.endswith("_TS") else ("mesh" if st.endswith("_MS") else "comp")))'
        '    r = subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3", "-S", kind, "-D" + st, "src/rhi/vulkan/shaders/ooo_vulkan.glsl", "-o", "/tmp/ci_vk.spv"], capture_output=True, text=True)'
        '    if r.returncode != 0: failed.append((st, r.stdout + r.stderr))'
        'print(f"Vulkan 1.3 GLSL stages passed: {len(stages)-len(failed)}/{len(stages)}")'
        'for st, err in failed: print("FAIL:", st, err)'
        'sys.exit(1 if failed else 0)'''
        'fi'
        'echo "[docker-linux] Configuring & building Release into $BUILD_DIR..."'
        'cmake -B "$BUILD_DIR" -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release'
        'cmake --build "$BUILD_DIR" --parallel'
        'if [ "$SKIP_TESTS" -eq 0 ]; then'
        '  echo "[docker-linux] Running unit tests..."'
        '  if [ -n "$FILTER" ]; then'
        '    stdbuf -oL -eL "$BUILD_DIR/ooo-tests" "$FILTER"'
        '  else'
        '    stdbuf -oL -eL "$BUILD_DIR/ooo-tests"'
        '  fi'
        '  echo "[docker-linux] Running headless MCP smoke test (120 tools)..."'
        '  python3 -u -c ''import json, subprocess, sys'
        'exe = sys.argv[1]'
        'reqs = [{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"docker-linux","version":"1"}}},{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}]'
        'p = subprocess.run([exe, "mcp", "--headless"], input="\n".join(json.dumps(r) for r in reqs)+"\n", text=True, capture_output=True)'
        'assert p.returncode == 0, p.stderr'
        'tools = [json.loads(l)["result"]["tools"] for l in p.stdout.splitlines() if l.startswith("{") and json.loads(l).get("id")==2][0]'
        'print("MCP tools:", len(tools))'
        'assert len(tools) == 120'' "$BUILD_DIR/ooo"'
        'fi'
        'echo "[docker-linux] Done."'
    )
    $innerCmd = $innerLines -join "`n"
    $innerB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($innerCmd))
    $bootstrap = "echo $innerB64 | base64 -d > /tmp/ooo_run.sh && bash /tmp/ooo_run.sh `"$@`""

    & $dockerCmd run --rm --init @platformArgs -v "${repoRoot}:/workspace" -w /workspace $imageName `
        bash -c $bootstrap -- $buildDir $skipShadersInt $skipTestsInt $Filter
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    if ($Cleanup) {
        Write-Host "[docker-linux] Cleaning up toolchain image '$imageName'..." -ForegroundColor DarkGray
        & $dockerCmd rmi -f $imageName 2>$null | Out-Null
    }
}
