#!/usr/bin/env bash
# Ephemeral, zero-password Linux build & test runner via Docker.
# Usage: ./scripts/build_linux_docker.sh [--filter <pat>] [--skip-tests] [--skip-shaders] [--keep-artifacts] [--cleanup] [--shell] [--platform <linux/amd64|linux/arm64>]

set -euo pipefail

IMAGE_NAME="ooo-engine-linux-toolchain"
PLATFORM=""
FILTER=""
SKIP_TESTS=0
SKIP_SHADERS=0
KEEP_ARTIFACTS=0
CLEANUP=0
SHELL_MODE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --filter)
      FILTER="${2:-}"
      shift 2
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --skip-shaders)
      SKIP_SHADERS=1
      shift
      ;;
    --keep-artifacts)
      KEEP_ARTIFACTS=1
      shift
      ;;
    --cleanup)
      CLEANUP=1
      shift
      ;;
    --shell)
      SHELL_MODE=1
      shift
      ;;
    --platform)
      PLATFORM="${2:-}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--filter <pat>] [--skip-tests] [--skip-shaders] [--keep-artifacts] [--cleanup] [--shell] [--platform <linux/amd64|linux/arm64>]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if ! command -v docker >/dev/null 2>&1; then
  echo "Error: docker is not installed or not on PATH." >&2
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "Error: Docker daemon is not running or unreachable." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PLATFORM_ARGS=()
if [[ -n "$PLATFORM" ]]; then
  PLATFORM_ARGS=(--platform "$PLATFORM")
fi

cleanup_fn() {
  if [[ "$CLEANUP" -eq 1 ]]; then
    docker rmi -f "$IMAGE_NAME" >/dev/null 2>&1 || true
  fi
}
trap cleanup_fn EXIT

echo "[docker-linux] Building toolchain stage image '$IMAGE_NAME' (no passwords, public ubuntu:24.04)..."
docker build "${PLATFORM_ARGS[@]}" --target toolchain -f "$REPO_ROOT/Dockerfile.linux" -t "$IMAGE_NAME" "$REPO_ROOT"

if [[ "$SHELL_MODE" -eq 1 ]]; then
  echo "[docker-linux] Starting ephemeral shell in /workspace (container removed on exit)..."
  exec docker run --rm --init -it "${PLATFORM_ARGS[@]}" -v "$REPO_ROOT:/workspace" -w /workspace "$IMAGE_NAME" bash
fi

BUILD_DIR="/tmp/build_linux"
if [[ "$KEEP_ARTIFACTS" -eq 1 ]]; then
  BUILD_DIR="/workspace/build_linux_docker"
fi

INNER_CMD=$(cat <<'EOF'
set -euo pipefail
cd /workspace
export OOO_ENGINE_ROOT=/workspace
BUILD_DIR="$1"
SKIP_SHADERS="$2"
SKIP_TESTS="$3"
FILTER="$4"

if [[ "$SKIP_SHADERS" -eq 0 ]]; then
  echo "[docker-linux] Validating live Vulkan 1.3 GLSL stages..."
  python3 -u -c '
import re, subprocess, sys
src = open("src/rhi/vulkan/shaders/ooo_vulkan.glsl").read()
stages = sorted(set(re.findall(r"OOO_STAGE_LIVE_[A-Z0-9_]+", src)))
failed = []
for st in stages:
    kind = "vert" if st.endswith("_VS") else ("frag" if st.endswith("_FS") else ("task" if st.endswith("_TS") else ("mesh" if st.endswith("_MS") else "comp")))
    r = subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3", "-S", kind, f"-D{st}", "src/rhi/vulkan/shaders/ooo_vulkan.glsl", "-o", "/tmp/ci_vk.spv"], capture_output=True, text=True)
    if r.returncode != 0:
        failed.append((st, r.stdout + r.stderr))
print(f"Vulkan 1.3 GLSL stages passed: {len(stages)-len(failed)}/{len(stages)}")
for st, err in failed:
    print("FAIL:", st, err)
sys.exit(1 if failed else 0)
'
fi

echo "[docker-linux] Configuring & building Release into $BUILD_DIR..."
cmake -B "$BUILD_DIR" -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --parallel

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  echo "[docker-linux] Running unit tests..."
  if [[ -n "$FILTER" ]]; then
    stdbuf -oL -eL "$BUILD_DIR/ooo-tests" "$FILTER"
  else
    stdbuf -oL -eL "$BUILD_DIR/ooo-tests"
  fi

  echo "[docker-linux] Running headless MCP smoke test (120 tools)..."
  python3 -u -c '
import json, subprocess, sys
exe = sys.argv[1]
reqs = [{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"docker-linux","version":"1"}}},{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}]
p = subprocess.run([exe, "mcp", "--headless"], input="\n".join(json.dumps(r) for r in reqs)+"\n", text=True, capture_output=True)
assert p.returncode == 0, p.stderr
tools = [json.loads(l)["result"]["tools"] for l in p.stdout.splitlines() if l.startswith("{") and json.loads(l).get("id")==2][0]
print("MCP tools:", len(tools))
assert len(tools) == 120
' "$BUILD_DIR/ooo"
fi
echo "[docker-linux] Done."
EOF
)

docker run --rm --init "${PLATFORM_ARGS[@]}" -v "$REPO_ROOT:/workspace" -w /workspace "$IMAGE_NAME" \
  bash -c "$INNER_CMD" -- "$BUILD_DIR" "$SKIP_SHADERS" "$SKIP_TESTS" "$FILTER"
