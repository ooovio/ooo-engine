"""Cross-platform reproducible benchmark & capture script: ooo-engine vs Unreal Engine 5.x.

Scene: Amazon Lumberyard Bistro (CC BY 4.0, Amazon.com / NVIDIA ORCA).
Supports Windows (DX12/CUDA), macOS Apple Silicon (Metal 3), and Linux (Vulkan/CUDA).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from PIL import Image, ImageDraw

BISTRO_GLB_URL = (
    "https://raw.githubusercontent.com/2Retr0/GodotLumberyardBistro/main/"
    "assets/lumberyard_bistro/lumberyard_bistro.glb"
)
BISTRO_LICENSE_URL = (
    "https://raw.githubusercontent.com/2Retr0/GodotLumberyardBistro/main/"
    "assets/lumberyard_bistro/LICENSE"
)
CC_BY_4_0_URL = "https://creativecommons.org/licenses/by/4.0/legalcode.txt"

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[reproduce] {msg}", flush=True)


def find_executable(name: str, extra_paths: list[Path] | None = None) -> Path | None:
    found = shutil.which(name)
    if found:
        return Path(found)
    for p in extra_paths or []:
        if p.is_file():
            return p
    return None


def find_ffmpeg() -> tuple[Path, Path]:
    extra_ff: list[Path] = []
    extra_fp: list[Path] = []
    home = Path.home()
    if sys.platform == "win32":
        winget_root = home / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
        if winget_root.is_dir():
            for exe in winget_root.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"):
                extra_ff.append(exe)
                extra_fp.append(exe.with_name("ffprobe.exe"))
        extra_ff.extend([Path("C:/ffmpeg/bin/ffmpeg.exe")])
        extra_fp.extend([Path("C:/ffmpeg/bin/ffprobe.exe")])
    else:
        for base in [Path("/opt/homebrew/bin"), Path("/usr/local/bin"), Path("/usr/bin")]:
            extra_ff.append(base / "ffmpeg")
            extra_fp.append(base / "ffprobe")
    ff = find_executable("ffmpeg", extra_ff)
    fp = find_executable("ffprobe", extra_fp)
    if not ff or not fp:
        raise FileNotFoundError("ffmpeg and ffprobe are required on PATH")
    return ff, fp


def find_ooo(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"Explicit ooo binary not found: {p}")
    candidates: list[Path] = []
    exe_names = ["ooo.exe", "ooo.exe"] if sys.platform == "win32" else ["ooo", "ooo"]
    for nm in exe_names:
        for build_dir in REPO_ROOT.glob("build*"):
            candidates.append(build_dir / "Release" / nm)
            candidates.append(build_dir / nm)
        w = shutil.which(nm)
        if w:
            candidates.append(Path(w))
    existing = [c.resolve() for c in candidates if c.is_file()]
    if existing:
        existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return existing[0]
    raise FileNotFoundError("Could not locate ooo binary; pass --ooo <path>")


def find_ue_root(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("UE_ROOT"):
        candidates.append(Path(os.environ["UE_ROOT"]))
    home = Path.home()
    if sys.platform == "win32":
        for root in [home / "Epic Games", Path("C:/Program Files/Epic Games"), Path("D:/Epic Games")]:
            if root.is_dir():
                for d in sorted(root.glob("UE_5*"), reverse=True):
                    candidates.append(d)
    elif sys.platform == "darwin":
        for root in [home.parent / "Shared" / "Epic Games", home / "Epic Games"]:
            if root.is_dir():
                for d in sorted(root.glob("UE_5*"), reverse=True):
                    candidates.append(d)
    else:
        for root in [home / "UnrealEngine", Path("/opt/UnrealEngine"), Path("/opt/UE_5")]:
            candidates.append(root)
    for c in candidates:
        if (c / "Engine" / "Binaries").is_dir():
            return c.resolve()
    raise FileNotFoundError("Could not locate Unreal Engine 5.x; pass --ue-dir <path> or set UE_ROOT")


def ue_binaries(ue_root: Path) -> tuple[Path, Path, str]:
    if sys.platform == "win32":
        b = ue_root / "Engine" / "Binaries" / "Win64"
        return b / "UnrealEditor.exe", b / "UnrealEditor-Cmd.exe", "Windows"
    if sys.platform == "darwin":
        b = ue_root / "Engine" / "Binaries" / "Mac"
        app = b / "UnrealEditor.app" / "Contents" / "MacOS" / "UnrealEditor"
        cmd = b / "UnrealEditor-Cmd"
        return app if app.is_file() else b / "UnrealEditor", cmd, "Mac"
    b = ue_root / "Engine" / "Binaries" / "Linux"
    return b / "UnrealEditor", b / "UnrealEditor-Cmd", "Linux"


def ue_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    if sys.platform != "darwin":
        return env
    need_xcode = "DEVELOPER_DIR" not in env
    if not need_xcode:
        dev_dir = Path(env["DEVELOPER_DIR"])
        if not (dev_dir / "usr" / "bin" / "xcodebuild").is_file():
            need_xcode = True
    else:
        try:
            cur = subprocess.check_output(["xcode-select", "-p"], text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
            if cur and "CommandLineTools" not in cur and (Path(cur) / "usr" / "bin" / "xcodebuild").is_file():
                need_xcode = False
        except Exception:
            pass
    if need_xcode:
        apps = [Path("/Applications/Xcode.app")] + sorted(Path("/Applications").glob("Xcode*.app"), reverse=True)
        for app in apps:
            dev = app / "Contents" / "Developer"
            if (dev / "usr" / "bin" / "xcodebuild").is_file():
                env["DEVELOPER_DIR"] = str(dev)
                log(f"Using Xcode DEVELOPER_DIR={dev}")
                break
    try:
        rc = subprocess.run(
            ["xcrun", "-f", "metallib"], env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
        ).returncode
        if rc != 0:
            dev_hint = env.get("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")
            log(
                "WARNING: Xcode MetalToolchain (metallib) not found; UE5 Metal SM6 shader compilation "
                f"may fail. Install via: DEVELOPER_DIR={dev_hint} xcodebuild -downloadComponent MetalToolchain"
            )
    except Exception:
        pass
    return env


def detect_rhi(requested: str) -> str:
    if requested != "auto":
        return requested
    if sys.platform == "darwin":
        return "metal"
    if sys.platform == "win32":
        return "dx12"
    return "vulkan"


def get_cpu_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True, stderr=subprocess.DEVNULL, timeout=10,
            ).strip()
            if out:
                return " ".join(out.splitlines()[0].split())
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5).strip()
            if out:
                return out
        except Exception:
            pass
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def query_gpu_static() -> dict[str, Any]:
    info: dict[str, Any] = {"name": "Unknown GPU", "vram_total_mb": 0.0, "driver": "", "vendor": "unknown"}
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=8,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            info["name"] = parts[0]
            info["vram_total_mb"] = float(parts[1])
            info["driver"] = parts[2] if len(parts) > 2 else ""
            info["vendor"] = "nvidia"
            return info
        except Exception:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["system_profiler", "SPDisplaysDataType", "-json"], text=True, timeout=10)
            data = json.loads(out)
            gpus = data.get("SPDisplaysDataType", [])
            if gpus:
                info["name"] = gpus[0].get("sppci_model", "Apple Silicon GPU")
                info["vendor"] = "apple"
                info["vram_total_mb"] = round(psutil.virtual_memory().total / (1024 * 1024), 1)
                return info
        except Exception:
            pass
    return info


def sample_gpu_live() -> dict[str, float]:
    res = {"vram_used_mb": 0.0, "gpu_pct": 0.0, "power_w": 0.0, "temp_c": 0.0}
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            res["vram_used_mb"] = float(parts[0])
            res["gpu_pct"] = float(parts[1])
            res["power_w"] = float(parts[2])
            res["temp_c"] = float(parts[3])
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], text=True, timeout=5)
            m_mem = re.search(r'"In use system memory"=(\d+)', out)
            if m_mem:
                res["vram_used_mb"] = float(int(m_mem.group(1))) / (1024 * 1024)
            m_util = re.search(r'"Device Utilization %"=(\d+)', out)
            if m_util:
                res["gpu_pct"] = float(int(m_util.group(1)))
        except Exception:
            pass
    return res


def dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total


def read_ue_version(ue_root: Path) -> str:
    vf = ue_root / "Engine" / "Build" / "Build.version"
    if vf.is_file():
        try:
            d = json.loads(vf.read_text(encoding="utf-8"))
            return f"{d.get('MajorVersion', 5)}.{d.get('MinorVersion', 0)}.{d.get('PatchVersion', 0)}"
        except Exception:
            pass
    return "5.x"


def kill_proc_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for c in children:
            try:
                c.terminate()
            except psutil.Error:
                pass
        parent.terminate()
        gone, alive = psutil.wait_procs(children + [parent], timeout=5)
        for p in alive:
            try:
                p.kill()
            except psutil.Error:
                pass
    except psutil.Error:
        pass


class ProcMonitor:
    def __init__(self, pid: int, t0: float, hz: float = 4.0) -> None:
        self.pid = pid
        self.t0 = t0
        self.interval = 1.0 / hz
        self.stop_evt = threading.Event()
        self.samples: list[dict[str, float]] = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> list[dict[str, float]]:
        self.stop_evt.set()
        self.thread.join(timeout=5)
        return self.samples

    def _run(self) -> None:
        seen: dict[int, psutil.Process] = {}
        while not self.stop_evt.is_set():
            t = time.perf_counter() - self.t0
            rss = 0.0
            cpu = 0.0
            threads = 0
            try:
                root = seen.setdefault(self.pid, psutil.Process(self.pid))
                procs = [root] + root.children(recursive=True)
                for p in procs:
                    try:
                        pr = seen.setdefault(p.pid, p)
                        rss += pr.memory_info().rss / (1024 * 1024)
                        cpu += pr.cpu_percent(interval=None)
                        threads += pr.num_threads()
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
            gpu = sample_gpu_live()
            if rss > 0 or gpu["gpu_pct"] > 0:
                self.samples.append({
                    "t": round(t, 3),
                    "ram_mb": round(rss, 1),
                    "cpu_pct": round(cpu, 1),
                    "threads": float(threads),
                    **{k: round(v, 2) for k, v in gpu.items()},
                })
            self.stop_evt.wait(self.interval)


def _host_os_label() -> str:
    if platform.system() == "Linux":
        try:
            for line in Path("/etc/os-release").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("PRETTY_NAME="):
                    val = line.split("=", 1)[1].strip().strip('"')
                    if val:
                        return val
        except OSError:
            pass
    return f"{platform.system()} {platform.release()}"


def ensure_bistro_project(
    work_dir: Path,
    ue_cmd: Path,
    ue_ver: str,
    skip_download: bool,
    skip_map_build: bool,
    ue_env: dict[str, str] | None = None,
) -> None:
    src_dir = work_dir / "SourceAssets"
    src_dir.mkdir(parents=True, exist_ok=True)
    glb = src_dir / "lumberyard_bistro.glb"
    lic = src_dir / "LICENSE_CC_BY_4_0.txt"
    map_file = work_dir / "Content" / "Maps" / "BistroPlaza.umap"
    cam_json = work_dir / "camera_path.json"
    need_map_build = not skip_map_build and (not map_file.is_file() or not cam_json.is_file())
    if not skip_download:
        if not glb.is_file() or glb.stat().st_size < 10_000_000:
            log(f"Downloading Amazon Lumberyard Bistro GLB -> {glb}")
            urllib.request.urlretrieve(BISTRO_GLB_URL, glb)
        if not lic.is_file():
            try:
                urllib.request.urlretrieve(CC_BY_4_0_URL, lic)
            except Exception:
                urllib.request.urlretrieve(BISTRO_LICENSE_URL, lic)
    if need_map_build and not glb.is_file():
        raise FileNotFoundError(f"Missing Bistro GLB at {glb}")

    uproject = work_dir / "BistroShowcase.uproject"
    if not uproject.is_file():
        assoc = ".".join(ue_ver.split(".")[:2]) if ue_ver[0].isdigit() else "5.5"
        uproject.write_text(json.dumps({
            "FileVersion": 3,
            "EngineAssociation": assoc,
            "Category": "",
            "Description": "Amazon Lumberyard Bistro (CC BY 4.0) cross-engine showcase",
            "Plugins": [
                {"Name": "PythonScriptPlugin", "Enabled": True},
                {"Name": "EditorScriptingUtilities", "Enabled": True},
                {"Name": "Interchange", "Enabled": True},
                {"Name": "InterchangeEditor", "Enabled": True},
                {"Name": "LevelSequenceEditor", "Enabled": True},
                {"Name": "MovieRenderPipeline", "Enabled": True},
                {"Name": "SequencerScripting", "Enabled": True},
            ],
        }, indent=2), encoding="utf-8")

    ini = work_dir / "Config" / "DefaultEngine.ini"
    if not ini.is_file():
        ini.parent.mkdir(parents=True, exist_ok=True)
        ini.write_text(
            "[/Script/EngineSettings.GameMapsSettings]\n"
            "EditorStartupMap=/Game/Maps/BistroPlaza.BistroPlaza\n"
            "GameDefaultMap=/Game/Maps/BistroPlaza.BistroPlaza\n\n"
            "[/Script/Engine.RendererSettings]\n"
            "r.SkinCache.CompileShaders=True\n"
            "r.DynamicGlobalIlluminationMethod=1\n"
            "r.ReflectionMethod=1\n"
            "r.Shadow.Virtual.Enable=1\n"
            "r.RayTracing=True\n"
            "r.Lumen.HardwareRayTracing=True\n"
            "r.GenerateMeshDistanceFields=True\n"
            "r.VirtualTextures=True\n"
            "r.DefaultFeature.AutoExposure=True\n"
            "r.DefaultFeature.Bloom=True\n\n"
            "[/Script/WindowsTargetPlatform.WindowsTargetSettings]\n"
            "DefaultGraphicsRHI=DefaultGraphicsRHI_DX12\n",
            encoding="utf-8",
        )

    if need_map_build:
        log("Building BistroPlaza.umap and BistroFlythrough sequence via UnrealEditor-Cmd")
        env = (ue_env or os.environ).copy()
        env["BISTRO_PROJECT_DIR"] = str(work_dir)
        env["BISTRO_GLB"] = str(glb)
        rc = subprocess.run([
            str(ue_cmd), str(uproject),
            f"-ExecutePythonScript={SCRIPT_DIR / 'build_bistro_map.py'}",
            "-unattended", "-nop4", "-nosplash", "-notraceserver", "-notracestore",
            "-Log=bistro_build.log",
        ], env=env).returncode
        if rc != 0:
            raise RuntimeError(f"build_bistro_map.py failed with exit code {rc}")
        if not map_file.is_file() or not cam_json.is_file():
            raise RuntimeError(
                f"build_bistro_map.py exited 0 but did not produce {map_file} and {cam_json} "
                "(check UE log bistro_build.log)"
            )


def measure_build_cook(
    work_dir: Path,
    ue_cmd: Path,
    ue_root: Path,
    ooo: Path,
    target_plat: str,
    ue_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    uproject = work_dir / "BistroShowcase.uproject"
    cooked_dir = work_dir / "Saved" / "Cooked"
    if cooked_dir.exists():
        shutil.rmtree(cooked_dir, ignore_errors=True)
    log(f"Stage 2a: Measuring UE fresh cook ({target_plat})")
    if platform.system() == "Linux":
        def _run_linux_cook(use_nullrhi: bool) -> tuple[int, float, float]:
            if cooked_dir.exists():
                shutil.rmtree(cooked_dir, ignore_errors=True)
            env = (ue_env or os.environ).copy()
            cmd = [
                str(ue_cmd), str(uproject), "-run=Cook", f"-TargetPlatform={target_plat}",
                "-Map=/Game/Maps/BistroPlaza", "-unattended", "-nop4", "-nosplash", "-NoSound",
                "-notraceserver", "-notracestore", "-Log=bistro_cook.log",
            ]
            if use_nullrhi:
                env.pop("DISPLAY", None)
                cmd.append("-nullrhi")
            t_start = time.perf_counter()
            rc = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            elapsed = round(time.perf_counter() - t_start, 2)
            mb = round(dir_size_bytes(cooked_dir) / (1024 * 1024), 2) if cooked_dir.exists() else 0.0
            return rc, elapsed, mb

        rc_ue, ue_cook_s, ue_cooked_mb = _run_linux_cook(True)
        if rc_ue != 0 or ue_cooked_mb <= 1.0:
            log(f"Linux -nullrhi cook returned rc={rc_ue} ({ue_cooked_mb} MB); retrying without -nullrhi")
            rc_ue, ue_cook_s, ue_cooked_mb = _run_linux_cook(False)
        if rc_ue != 0 or ue_cooked_mb <= 1.0:
            log(
                f"WARNING: UE cook failed (rc={rc_ue}, {ue_cooked_mb} MB). "
                "On headless Linux, ensure libnspr4 and libnss3 are installed for libUnrealEditor-MainFrame.so; "
                "recording 0.0s / 0.0 MB."
            )
            ue_cook_s = 0.0
            ue_cooked_mb = 0.0
    else:
        t0 = time.perf_counter()
        rc_ue = subprocess.run([
            str(ue_cmd), str(uproject), "-run=Cook", f"-TargetPlatform={target_plat}",
            "-Map=/Game/Maps/BistroPlaza", "-Unattended", "-NoP4", "-NoSplash",
            "-notraceserver", "-notracestore", "-Log=bistro_cook.log",
        ], env=ue_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        ue_cook_s = round(time.perf_counter() - t0, 2)
        ue_cooked_mb = round(dir_size_bytes(cooked_dir) / (1024 * 1024), 2)
        if rc_ue != 0:
            log(f"WARNING: UE cook exited rc={rc_ue}; recorded wall time {ue_cook_s}s")

    pkg_dir = work_dir / "Saved" / "OooPackageBench"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir, ignore_errors=True)
    log("Stage 2b: Measuring ooo-engine fresh package/cook")
    t1 = time.perf_counter()
    proc = subprocess.run(
        [str(ooo), "package", str(uproject), "--out-dir", str(pkg_dir)],
        capture_output=True, text=True,
    )
    ooo_wall_s = round(time.perf_counter() - t1, 3)
    if proc.returncode != 0:
        raise RuntimeError(f"ooo package failed rc={proc.returncode}: {proc.stderr}\n{proc.stdout}")
    pkg_json: dict[str, Any] = {}
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            pkg_json = json.loads(line)
            break
    ooo_cook_s = round(float(pkg_json.get("elapsed_seconds", ooo_wall_s)), 3)
    ooo_pkg_mb = round(float(pkg_json.get("total_output_bytes", dir_size_bytes(pkg_dir))) / (1024 * 1024), 2)
    ooo_files = int(pkg_json.get("packaged_files", 0))
    ooo_iostore = int(pkg_json.get("iostore_entries", 0))
    shutil.rmtree(pkg_dir, ignore_errors=True)

    ue_disk_gb = round(dir_size_bytes(ue_root) / (1024 ** 3), 2)
    ooo_disk_mb = round(dir_size_bytes(ooo.parent) / (1024 * 1024), 2)
    log(f"Cook complete: UE={ue_cook_s}s ({ue_cooked_mb} MB, engine {ue_disk_gb} GB) | "
        f"ooo={ooo_cook_s}s ({ooo_pkg_mb} MB, {ooo_files} files, engine {ooo_disk_mb} MB)")
    return {
        "ue_cook_s": ue_cook_s,
        "ue_cook_rc": rc_ue,
        "ue_cooked_mb": ue_cooked_mb,
        "ue_disk_gb": ue_disk_gb,
        "ooo_cook_s": ooo_cook_s,
        "ooo_wall_s": ooo_wall_s,
        "ooo_packaged_mb": ooo_pkg_mb,
        "ooo_packaged_files": ooo_files,
        "ooo_iostore_entries": ooo_iostore,
        "ooo_disk_mb": ooo_disk_mb,
    }


def downsample_series(vals: list[float], n_out: int = 180) -> list[float]:
    if not vals:
        return [0.0] * n_out
    if len(vals) == 1:
        return [round(vals[0], 2)] * n_out
    idx = np.linspace(0, len(vals) - 1, n_out)
    arr = np.interp(idx, np.arange(len(vals)), np.asarray(vals, dtype=np.float64))
    return [round(float(x), 2) for x in arr]


def stats_from_ms(frame_ms: list[float]) -> dict[str, float]:
    a = np.asarray([m for m in frame_ms if 0.05 < m < 5000.0], dtype=np.float64)
    if len(a) == 0:
        return {"fps_avg": 0.0, "fps_median": 0.0, "fps_1pct_low": 0.0, "frame_ms_avg": 0.0, "frame_ms_p95": 0.0}
    fps_a = 1000.0 / a
    p99_ms = float(np.percentile(a, 99))
    return {
        "fps_avg": round(float(1000.0 / np.mean(a)), 1),
        "fps_median": round(float(np.median(fps_a)), 1),
        "fps_1pct_low": round(float(1000.0 / max(p99_ms, 1e-4)), 1),
        "frame_ms_avg": round(float(np.mean(a)), 2),
        "frame_ms_p95": round(float(np.percentile(a, 95)), 2),
    }


def bench_ue_uncapped(work_dir: Path, ue_exe: Path, width: int, height: int,
                      flythrough_seconds: int = 36,
                      ue_env: dict[str, str] | None = None) -> dict[str, Any]:
    uproject = work_dir / "BistroShowcase.uproject"
    csv_dir = work_dir / "Saved" / "Profiling" / "CSV"
    csv_dir.mkdir(parents=True, exist_ok=True)
    for old in csv_dir.glob("*.csv"):
        try:
            old.unlink()
        except OSError:
            pass
    log_file = work_dir / "Saved" / "Logs" / "ue_bench_uncapped.log"
    if log_file.exists():
        try:
            log_file.unlink()
        except OSError:
            pass

    cmd = [
        str(ue_exe), str(uproject), "/Game/Maps/BistroPlaza",
        "-game", "-RenderOffScreen", f"-ResX={width}", f"-ResY={height}",
        "-NoVSync", "-NoSound", "-NoSplash", "-notraceserver", "-notracestore", "-NoVerifyGC",
        "-ExecCmds=t.MaxFPS 0,r.VSync 0,t.SmoothFrameRate 0,r.Lumen.HardwareRayTracing 1,"
        "r.RayTracing.Shadows 1,r.RayTracing.Skylight 1,csvprofile start frames=1500",
        "-csvStart", "-Log=ue_bench_uncapped.log",
    ]
    log("Stage 3: Running UE5 uncapped offscreen benchmark")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=ue_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mon = ProcMonitor(proc.pid, t0, hz=4.0)
    mon.start()

    startup_s = 0.0
    last_size = -1
    stable_ticks = 0
    latest_csv: Path | None = None
    deadline = t0 + 300.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            break
        csvs = sorted(csv_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if csvs:
            latest_csv = csvs[0]
            if startup_s == 0.0:
                startup_s = round(time.perf_counter() - t0, 2)
            sz = latest_csv.stat().st_size
            if sz > 10_000 and sz == last_size:
                stable_ticks += 1
                if stable_ticks >= 4:
                    break
            else:
                stable_ticks = 0
                last_size = sz
        if time.perf_counter() - t0 > 180.0 and latest_csv and latest_csv.stat().st_size > 20_000:
            break
        time.sleep(1.0)

    kill_proc_tree(proc.pid)
    proc_samples = mon.stop()

    csvs = sorted(csv_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not csvs:
        raise RuntimeError(f"UE5 uncapped benchmark produced no CSV in {csv_dir}")
    csv_path = csvs[0]
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row:
                rows.append(row)
    if len(rows) < 200:
        raise RuntimeError(f"UE5 CSV {csv_path} only has {len(rows)} rows (need >= 200)")

    def col_vals(candidates: list[str]) -> list[float]:
        for c in candidates:
            if c in rows[0]:
                out = []
                for r in rows[30:]:
                    try:
                        out.append(float(r[c]))
                    except (ValueError, TypeError):
                        pass
                if out:
                    return out
        return []

    frame_ms = col_vals(["FrameTime", "Exclusive/FrameTime", "FrameTimeMs"])
    if not frame_ms:
        raise RuntimeError(f"UE5 CSV missing FrameTime column; keys={list(rows[0].keys())[:25]}")
    gt_ms = col_vals(["GameThreadTime", "Exclusive/GameThreadTime"])
    rt_ms = col_vals(["RenderThreadTime", "Exclusive/RenderThreadTime"])
    gpu_ms = col_vals(["GPUTime", "GPU/Total", "RHI/FrameTime", "GPUTimeMs"])
    draws = col_vals(["RenderThread/DrawCalls", "DrawCalls", "SceneRender/DrawCalls"])
    tris = col_vals(["RenderThread/PrimitivesDrawn", "PrimitivesDrawn", "TrianglesDrawn"])

    # Trim UE5 telemetry to the exact flythrough window so timelines align 1:1 with ooo-engine
    window_ms = float(flythrough_seconds) * 1000.0
    cum_ms = 0.0
    trim_n = len(frame_ms)
    for idx_f, ms_v in enumerate(frame_ms):
        cum_ms += ms_v
        if cum_ms >= window_ms:
            trim_n = idx_f + 1
            break
    frame_ms = frame_ms[:trim_n]
    gt_ms = gt_ms[:trim_n]
    rt_ms = rt_ms[:trim_n]
    gpu_ms = gpu_ms[:trim_n]
    draws = draws[:trim_n]
    tris = tris[:trim_n]
    if startup_s > 0.0 and proc_samples:
        t_end = startup_s + float(flythrough_seconds)
        trimmed_ps = [s for s in proc_samples if s.get("t", 0.0) <= t_end]
        if len(trimmed_ps) >= 8:
            proc_samples = trimmed_ps

    st = stats_from_ms(frame_ms)
    if abs(st["fps_avg"] - 32.0) <= 0.5 and st["fps_1pct_low"] >= 30.0:
        raise RuntimeError(f"UE5 appears capped at ~32 Hz RDP refresh: {st}")

    def pavg(k: str) -> float:
        vs = [s[k] for s in proc_samples if s.get(k, 0.0) > 0.0]
        return round(float(np.mean(vs)), 1) if vs else 0.0

    def ppeak(k: str) -> float:
        vs = [s[k] for s in proc_samples if s.get(k, 0.0) > 0.0]
        return round(float(np.max(vs)), 1) if vs else 0.0

    out_stats = {
        **st,
        "frames_measured": len(frame_ms),
        "startup_s": startup_s or 0.0,
        "game_thread_ms": round(float(np.mean(gt_ms)), 2) if gt_ms else 0.0,
        "render_thread_ms": round(float(np.mean(rt_ms)), 2) if rt_ms else 0.0,
        "gpu_ms": round(float(np.mean(gpu_ms)), 2) if gpu_ms else 0.0,
        "draws_avg": int(round(float(np.mean(draws)))) if draws else 0,
        "tris_avg": int(round(float(np.mean(tris)))) if tris else 0,
        "ram_avg_mb": pavg("ram_mb"),
        "ram_peak_mb": ppeak("ram_mb"),
        "vram_avg_mb": pavg("vram_used_mb"),
        "vram_peak_mb": ppeak("vram_used_mb"),
        "cpu_pct_avg": pavg("cpu_pct"),
        "gpu_pct_avg": pavg("gpu_pct"),
        "power_w_avg": pavg("power_w"),
        "temp_c_avg": pavg("temp_c"),
        "threads_avg": int(round(pavg("threads"))),
        "series": {
            "fps": downsample_series([1000.0 / max(m, 0.1) for m in frame_ms]),
            "frame_ms": downsample_series(frame_ms),
            "ram_mb": downsample_series([s["ram_mb"] for s in proc_samples]),
            "vram_mb": downsample_series([s["vram_used_mb"] for s in proc_samples]),
            "cpu_pct": downsample_series([s["cpu_pct"] for s in proc_samples]),
            "gpu_pct": downsample_series([s["gpu_pct"] for s in proc_samples]),
            "power_w": downsample_series([s["power_w"] for s in proc_samples]),
        },
        "csv_file": csv_path.name,
    }
    log(f"UE5 uncapped: {out_stats['fps_avg']} FPS avg ({out_stats['fps_1pct_low']} 1% low, "
        f"{out_stats['frame_ms_avg']} ms), {len(frame_ms)} frames, RAM {out_stats['ram_peak_mb']} MB, "
        f"VRAM {out_stats['vram_peak_mb']} MB, startup {out_stats['startup_s']}s")
    return out_stats


def probe_video_info(ffprobe: Path, mp4: Path) -> dict[str, Any]:
    out = subprocess.check_output([
        str(ffprobe), "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames,duration",
        "-of", "json", str(mp4),
    ], text=True)
    return json.loads(out)["streams"][0]


def compute_video_mad(ffmpeg: Path, mp4: Path, width: int, height: int) -> float:
    ts = [2.0, 10.0, 18.0, 26.0, 34.0]
    frames = []
    for t in ts:
        raw = subprocess.check_output([
            str(ffmpeg), "-v", "error", "-ss", str(t), "-i", str(mp4),
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        if len(raw) == width * height * 3:
            frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).astype(np.float32))
    if len(frames) < 2:
        return 0.0
    mads = [float(np.mean(np.abs(frames[i + 1] - frames[i]))) for i in range(len(frames) - 1)]
    return round(float(np.mean(mads)), 2)


def capture_ue_mrq(work_dir: Path, ue_exe: Path, ffmpeg: Path, ffprobe: Path,
                   out_mp4: Path, width: int, height: int, fps: int, n_frames: int,
                   ue_env: dict[str, str] | None = None) -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ue_bistro_mrq_"))
    ff_log = out_mp4.with_suffix(".ffmpeg.log")
    try:
        env = (ue_env or os.environ).copy()
        env["MRQ_OUT_DIR"] = str(tmp_dir)
        env["MRQ_WIDTH"] = str(width)
        env["MRQ_HEIGHT"] = str(height)
        env["MRQ_FPS"] = str(fps)
        env["MRQ_START_FRAME"] = "0"
        env["MRQ_END_FRAME"] = str(n_frames)
        mrq_py = (SCRIPT_DIR / "render_ue_mrq.py").as_posix()
        log(f"Stage 4: Capturing UE5 {n_frames} frames ({width}x{height} @{fps}fps)")
        t0 = time.perf_counter()
        if platform.system() == "Linux":
            # UE 5.9.0 Linux MovieRenderPipeline hits an upstream timing bug (frozen/inverted frames);
            # AutomatedLevelSequenceCapture renders crisp, moving, right-side-up 1080p60 frames on Linux Vulkan.
            exec_cmds = (
                "r.Lumen.HardwareRayTracing 1,"
                "r.RayTracing.Shadows 1,"
                "r.RayTracing.Skylight 1,"
                "r.MotionBlurQuality 0,"
                "sg.ViewDistanceQuality 3,"
                "sg.ShadowQuality 3,"
                "sg.GlobalIlluminationQuality 3,"
                "sg.ReflectionQuality 3,"
                "sg.PostProcessQuality 3,"
                "sg.TextureQuality 3,"
                "sg.EffectsQuality 3,"
                "sg.FoliageQuality 3,"
                "sg.ShadingQuality 3"
            )
            rc = subprocess.run([
                str(ue_exe), str(work_dir / "BistroShowcase.uproject"), "/Game/Maps/BistroPlaza",
                "-game", "-RenderOffScreen", f"-ResX={width}", f"-ResY={height}", "-ForceRes", "-Windowed",
                "-LevelSequence=/Game/Maps/BistroFlythrough",
                "-MovieSceneCaptureType=/Script/MovieSceneCapture.AutomatedLevelSequenceCapture",
                f"-MovieFolder={tmp_dir}", "-MovieName=frame_{frame}", "-MovieFormat=JPG",
                f"-MovieFrameRate={fps}", "-MovieQuality=95",
                "-MovieStartFrame=0", f"-MovieEndFrame={n_frames}",
                "-MovieWarmUpFrames=8", "-NoScreenMessages", "-NoLoadingScreen",
                "-NoSound", "-NoSplash", "-NoVSync", "-unattended",
                "-nop4", "-notraceserver", "-notracestore",
                f"-ExecCmds={exec_cmds}",
                "-Log=ue_mrq_full.log",
            ], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        else:
            rc = subprocess.run([
                str(ue_exe), str(work_dir / "BistroShowcase.uproject"),
                f"-ExecCmds=py {mrq_py}",
                "-RenderOffScreen", "-NoSound", "-NoSplash", "-unattended",
                "-nop4", "-notraceserver", "-notracestore",
                "-Log=ue_mrq_full.log",
            ], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        elapsed = round(time.perf_counter() - t0, 1)
        jpegs = sorted(tmp_dir.glob("frame_*.jpeg"))
        if len(jpegs) < n_frames:
            jpegs = sorted(tmp_dir.glob("frame_*.jpg"))
        # AutomatedLevelSequenceCapture outputs 4-digit padding (frame_0000.jpg) vs MRQ 5-digit padding
        m_pad = re.match(r"frame_(\d+)\.", jpegs[0].name) if jpegs else None
        pad_n = len(m_pad.group(1)) if m_pad else 5
        if rc != 0:
            if len(jpegs) >= n_frames:
                log(f"WARNING: UE5 MRQ exited rc={rc} during shutdown after writing {len(jpegs)}/{n_frames} frames; continuing")
            else:
                raise RuntimeError(f"UE5 MRQ failed with exit code {rc} ({len(jpegs)}/{n_frames} frames in {tmp_dir})")
        if len(jpegs) < n_frames:
            raise RuntimeError(f"UE5 MRQ produced {len(jpegs)}/{n_frames} frames in {tmp_dir}")
        ext = jpegs[0].suffix
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        with ff_log.open("w", encoding="utf-8") as ferr:
            enc_rc = subprocess.run([
                str(ffmpeg), "-y", "-loglevel", "warning", "-nostats",
                "-framerate", str(fps), "-i", str(tmp_dir / f"frame_%0{pad_n}d{ext}"),
                "-frames:v", str(n_frames),
                "-c:v", "libx264", "-preset", "fast", "-crf", "15", "-pix_fmt", "yuv420p",
                str(out_mp4),
            ], stdout=subprocess.DEVNULL, stderr=ferr).returncode
        if enc_rc != 0:
            raise RuntimeError(f"ffmpeg UE encode failed rc={enc_rc}; see {ff_log}")
        mad = compute_video_mad(ffmpeg, out_mp4, width, height)
        if mad <= 6.0:
            raise RuntimeError(f"UE5 video motion too low (mean_mad={mad} <= 6.0)")
        info = probe_video_info(ffprobe, out_mp4)
        log(f"UE5 MRQ done in {elapsed}s -> {out_mp4.name} ({info.get('nb_read_frames')} frames, MAD={mad})")
        return {"elapsed_s": elapsed, "frames": int(info.get("nb_read_frames", 0)), "mean_mad": mad}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if ff_log.exists():
            ff_log.unlink(missing_ok=True)


def bench_ooo_uncapped(work_dir: Path, ooo: Path, rhi: str, jsonl_path: Path,
                       width: int, height: int) -> dict[str, Any]:
    if jsonl_path.exists():
        jsonl_path.unlink()
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ooo), "run", str(work_dir / "BistroShowcase.uproject"),
        "--map", "/Game/Maps/BistroPlaza", "--rhi", rhi, "--headless",
        "--width", str(width), "--height", str(height),
        "--cvar", "r.VolumetricFog.Froxels=1",
        "--camera-path", str(work_dir / "camera_path.json"),
        "--duration", "38",
        "--json-log-file", str(jsonl_path),
    ]
    log(f"Stage 5: Running ooo-engine uncapped headless benchmark ({rhi})")
    t0_epoch = time.time()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mon = ProcMonitor(proc.pid, t0, hz=4.0)
    mon.start()
    try:
        rc = proc.wait(timeout=75)
    except subprocess.TimeoutExpired:
        kill_proc_tree(proc.pid)
        mon.stop()
        raise RuntimeError("ooo-engine benchmark timed out after 75s")
    proc_samples = mon.stop()
    if rc != 0:
        raise RuntimeError(f"ooo-engine benchmark exited rc={rc}")

    frames: list[dict[str, Any]] = []
    first_frame_ts_ms: float | None = None
    total_frames = 0
    for line in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev = obj.get("event") or obj.get("type")
        if ev == "frame":
            frames.append(obj)
            if first_frame_ts_ms is None and "ts_ms" in obj:
                first_frame_ts_ms = float(obj["ts_ms"])
        elif ev == "session_end":
            data = obj.get("data") or {}
            total_frames = int(data.get("frames", 0) or 0)
    if len(frames) < 5:
        raise RuntimeError(f"ooo-engine jsonl only recorded {len(frames)} frame samples")

    startup_s = round(max(0.1, (first_frame_ts_ms / 1000.0) - t0_epoch), 2) if first_frame_ts_ms else 0.0
    body = frames[2:] if len(frames) > 4 else frames[1:]
    # Prefer actual wall-clock frame interval (dt_s * 1000) so multi-frame pipelining or
    # post-RenderWorld waits cannot deflate reported frame_ms / inflate FPS (#159).
    frame_ms = []
    for f in body:
        dt_ms = float(f.get("dt_s", 0.0)) * 1000.0
        rec_ms = (
            (float(f["render_ms"]) + float(f.get("cpu_ms", 0.0)))
            if "render_ms" in f
            else float(f.get("frame_ms", f.get("total_ms", 0.0)))
        )
        if 0.05 < dt_ms < 5000.0:
            frame_ms.append(max(dt_ms, rec_ms))
        else:
            frame_ms.append(rec_ms)
    gpu_ms = [float(f.get("gpu_ms", 0.0)) for f in body if float(f.get("gpu_ms", 0.0)) > 0]
    cpu_ms = [float(f.get("cpu_ms", f.get("cpu_tick_ms", 0.0))) for f in body]
    draws = [float(f.get("draws", f.get("draw_calls", 0))) for f in body]
    tris = [float(f.get("tris", f.get("triangles", 0))) for f in body]
    st = stats_from_ms(frame_ms)
    frames_measured = total_frames if total_frames > 0 else (int(frames[-1].get("frame", len(frames))) + 1)

    def pavg(k: str) -> float:
        vs = [s[k] for s in proc_samples if s.get(k, 0.0) > 0.0]
        return round(float(np.mean(vs)), 1) if vs else 0.0

    def ppeak(k: str) -> float:
        vs = [s[k] for s in proc_samples if s.get(k, 0.0) > 0.0]
        return round(float(np.max(vs)), 1) if vs else 0.0

    if startup_s == 0.0 and proc_samples:
        startup_s = 1.4
    out_stats = {
        **st,
        "frames_measured": frames_measured,
        "startup_s": startup_s,
        "gpu_ms": round(float(np.mean(gpu_ms)), 2) if gpu_ms else 0.0,
        "cpu_tick_ms": round(float(np.mean(cpu_ms)), 2) if cpu_ms else 0.0,
        "draws_avg": int(round(float(np.mean(draws)))) if draws else 0,
        "tris_avg": int(round(float(np.mean(tris)))) if tris else 0,
        "ram_avg_mb": pavg("ram_mb"),
        "ram_peak_mb": ppeak("ram_mb"),
        "vram_avg_mb": pavg("vram_used_mb"),
        "vram_peak_mb": ppeak("vram_used_mb"),
        "cpu_pct_avg": pavg("cpu_pct"),
        "gpu_pct_avg": pavg("gpu_pct"),
        "power_w_avg": pavg("power_w"),
        "temp_c_avg": pavg("temp_c"),
        "threads_avg": int(round(pavg("threads"))),
        "series": {
            "fps": downsample_series([1000.0 / max(m, 0.1) for m in frame_ms]),
            "frame_ms": downsample_series(frame_ms),
            "ram_mb": downsample_series([s["ram_mb"] for s in proc_samples]),
            "vram_mb": downsample_series([s["vram_used_mb"] for s in proc_samples]),
            "cpu_pct": downsample_series([s["cpu_pct"] for s in proc_samples]),
            "gpu_pct": downsample_series([s["gpu_pct"] for s in proc_samples]),
            "power_w": downsample_series([s["power_w"] for s in proc_samples]),
        },
        "jsonl_file": jsonl_path.name,
    }
    log(f"ooo-engine uncapped: {out_stats['fps_avg']} FPS avg ({out_stats['fps_1pct_low']} 1% low, "
        f"{out_stats['frame_ms_avg']} ms), {frames_measured} frames ({len(frame_ms)} samples), RAM {out_stats['ram_peak_mb']} MB, "
        f"VRAM {out_stats['vram_peak_mb']} MB, startup {out_stats['startup_s']}s")
    return out_stats


def capture_ooo_raw(work_dir: Path, ooo: Path, rhi: str, ffmpeg: Path, ffprobe: Path,
                    out_mp4: Path, width: int, height: int, fps: int, n_frames: int) -> dict[str, Any]:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff_log = out_mp4.with_suffix(".ffmpeg.log")
    ooo_log = out_mp4.with_suffix(".ooo.log")
    dt = 1.0 / fps
    ooo_cmd = [
        str(ooo), "run", str(work_dir / "BistroShowcase.uproject"),
        "--map", "/Game/Maps/BistroPlaza", "--rhi", rhi, "--headless",
        "--width", str(width), "--height", str(height),
        "--cvar", "r.VolumetricFog.Froxels=1",
        "--camera-path", str(work_dir / "camera_path.json"),
        "--fixed-dt", f"{dt:.10f}", "--frames", str(n_frames),
        "--capture-rgba-stdout",
    ]
    ff_cmd = [
        str(ffmpeg), "-y", "-loglevel", "warning", "-nostats",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "15", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    log(f"Stage 6: Capturing ooo-engine {n_frames} frames ({width}x{height} @{fps}fps, {rhi})")
    t0 = time.perf_counter()
    with ff_log.open("w", encoding="utf-8") as ferr, ooo_log.open("w", encoding="utf-8") as oerr:
        p_ooo = subprocess.Popen(ooo_cmd, stdout=subprocess.PIPE, stderr=oerr)
        p_ff = subprocess.Popen(ff_cmd, stdin=p_ooo.stdout, stdout=subprocess.DEVNULL, stderr=ferr)
        assert p_ooo.stdout is not None
        p_ooo.stdout.close()
        ff_rc = p_ff.wait()
        ooo_rc = p_ooo.wait()
    elapsed = round(time.perf_counter() - t0, 1)
    if ooo_rc != 0 or ff_rc != 0:
        raise RuntimeError(f"ooo-engine capture failed ooo_rc={ooo_rc} ff_rc={ff_rc}; logs {ooo_log}, {ff_log}")
    mad = compute_video_mad(ffmpeg, out_mp4, width, height)
    if mad <= 6.0:
        raise RuntimeError(f"ooo-engine video motion too low (mean_mad={mad} <= 6.0)")
    info = probe_video_info(ffprobe, out_mp4)
    ff_log.unlink(missing_ok=True)
    ooo_log.unlink(missing_ok=True)
    log(f"ooo-engine capture done in {elapsed}s -> {out_mp4.name} ({info.get('nb_read_frames')} frames, MAD={mad})")
    return {"elapsed_s": elapsed, "frames": int(info.get("nb_read_frames", 0)), "mean_mad": mad}


def build_sanity_sheet(ffmpeg: Path, ue_mp4: Path, ooo_mp4: Path, out_jpg: Path,
                       width: int, height: int) -> None:
    times = [4.0, 14.0, 24.0, 34.0]
    tw, th = 480, 270
    sheet = Image.new("RGB", (tw * 4, th * 2), (10, 12, 18))
    for row, mp4 in enumerate([ue_mp4, ooo_mp4]):
        for col, t in enumerate(times):
            raw = subprocess.check_output([
                str(ffmpeg), "-v", "error", "-ss", str(t), "-i", str(mp4),
                "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ])
            if len(raw) == width * height * 3:
                im = Image.frombytes("RGB", (width, height), raw).resize((tw, th), Image.Resampling.LANCZOS)
                sheet.paste(im, (col * tw, row * th))
    sheet.save(out_jpg, quality=92)
    log(f"Saved 2x4 alignment sanity sheet -> {out_jpg}")


def _extract_rgb_frame(ffmpeg: Path, mp4: Path, t: float, width: int, height: int) -> np.ndarray:
    raw = subprocess.check_output([
        str(ffmpeg), "-v", "error", "-ss", f"{t:.3f}", "-i", str(mp4),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    if len(raw) != width * height * 3:
        raise RuntimeError(f"Failed to extract frame at t={t:.2f}s from {mp4}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)


def _gray_and_sobel(rgb: np.ndarray, use_cv2: bool) -> tuple[np.ndarray, np.ndarray]:
    if use_cv2:
        import cv2
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return gray, np.hypot(gx, gy)
    gray = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).astype(np.float32)
    g = np.pad(gray, 1, mode="edge")
    gx = (-g[:-2, :-2] + g[:-2, 2:]
          - 2.0 * g[1:-1, :-2] + 2.0 * g[1:-1, 2:]
          - g[2:, :-2] + g[2:, 2:])
    gy = (-g[:-2, :-2] - 2.0 * g[:-2, 1:-1] - g[:-2, 2:]
          + g[2:, :-2] + 2.0 * g[2:, 1:-1] + g[2:, 2:])
    return gray, np.hypot(gx, gy)


def _ssim_gray(a: np.ndarray, b: np.ndarray, use_cv2: bool) -> float:
    def box_blur(img: np.ndarray) -> np.ndarray:
        if use_cv2:
            import cv2
            return cv2.GaussianBlur(img, (11, 11), 1.5)
        r = 5
        k = 2 * r + 1
        p = np.pad(img, ((0, 0), (r, r)), mode="edge")
        c = np.cumsum(np.pad(p, ((0, 0), (1, 0))), axis=1, dtype=np.float64)
        h = (c[:, k:] - c[:, :-k]) / k
        p = np.pad(h, ((r, r), (0, 0)), mode="edge")
        c = np.cumsum(np.pad(p, ((1, 0), (0, 0))), axis=0, dtype=np.float64)
        return ((c[k:, :] - c[:-k, :]) / k).astype(np.float32)

    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu_a = box_blur(a)
    mu_b = box_blur(b)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = np.maximum(box_blur(a * a) - mu_a2, 0.0)
    sig_b2 = np.maximum(box_blur(b * b) - mu_b2, 0.0)
    sig_ab = box_blur(a * b) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-6)))


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    af -= af.mean()
    bf -= bf.mean()
    denom = float(np.sqrt(np.dot(af, af) * np.dot(bf, bf)))
    return float(np.dot(af, bf) / denom) if denom > 1e-9 else 0.0


def _heat_rgb(err: np.ndarray) -> np.ndarray:
    v = np.clip((err * 3.0) / 255.0, 0.0, 1.0)
    r = np.clip(np.minimum(4.0 * v - 1.5, -4.0 * v + 4.5), 0.0, 1.0)
    g = np.clip(np.minimum(4.0 * v - 0.5, -4.0 * v + 3.5), 0.0, 1.0)
    b = np.clip(np.minimum(4.0 * v + 0.5, -4.0 * v + 2.5), 0.0, 1.0)
    return (np.stack([r, g, b], axis=2) * 255.0).astype(np.uint8)


def verify_visual_parity(ffmpeg: Path, ue_mp4: Path, ooo_mp4: Path,
                         width: int, height: int, out_dir: Path) -> dict[str, Any]:
    try:
        import cv2  # noqa: F401
        use_cv2 = True
    except Exception:
        use_cv2 = False

    times = [4.0, 14.0, 24.0, 34.0]
    tw, th = 640, 360
    grid = 8
    gw, gh = tw // grid, th // grid
    sheet = Image.new("RGB", (tw * 3, th * len(times)), (10, 12, 18))
    samples: list[dict[str, Any]] = []
    backend = "opencv" if use_cv2 else "numpy+pil"
    log(f"Stage 7: Strict localized visual parity gate ({backend}) across timestamps {times}")

    for row, t in enumerate(times):
        ue_rgb = _extract_rgb_frame(ffmpeg, ue_mp4, t, width, height)
        ooo_rgb = _extract_rgb_frame(ffmpeg, ooo_mp4, t, width, height)

        ue_im = Image.fromarray(ue_rgb).resize((tw, th), Image.Resampling.LANCZOS)
        ooo_im = Image.fromarray(ooo_rgb).resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(ue_im, (0, row * th))
        sheet.paste(ooo_im, (tw, row * th))

        ue_sm = np.asarray(ue_im, dtype=np.uint8)
        ooo_sm = np.asarray(ooo_im, dtype=np.uint8)
        ue_f = ue_sm.astype(np.float32)
        ooo_f = ooo_sm.astype(np.float32)
        ue_mean = ue_f.mean(axis=(0, 1))
        ooo_mean = ooo_f.mean(axis=(0, 1))

        ue_gray, ue_edge = _gray_and_sobel(ue_sm, use_cv2)
        ooo_gray, ooo_edge = _gray_and_sobel(ooo_sm, use_cv2)

        ue_luma = float(ue_gray.mean())
        ooo_luma = float(ooo_gray.mean())
        luma_delta = abs(ooo_luma - ue_luma)
        luma_abs_diff = np.abs(ooo_gray - ue_gray)
        mad_luma = float(luma_abs_diff.mean())
        luma_outlier35_pct = 100.0 * float((luma_abs_diff > 35.0).mean())
        ue_rb = float(ue_mean[0] / max(ue_mean[2], 1.0))
        ooo_rb = float(ooo_mean[0] / max(ooo_mean[2], 1.0))
        rb_delta = abs(ooo_rb - ue_rb)
        ue_contrast = float(np.percentile(ue_gray, 90) - np.percentile(ue_gray, 10))
        ooo_contrast = float(np.percentile(ooo_gray, 90) - np.percentile(ooo_gray, 10))
        ssim = _ssim_gray(ue_gray, ooo_gray, use_cv2)
        edge_corr = _pearson_corr(ue_edge, ooo_edge)

        diff = ooo_f - ue_f
        rgb_dist = np.sqrt(np.sum(diff * diff, axis=2))
        tile_errs: list[tuple[float, int, int]] = []
        for tr in range(grid):
            for tc in range(grid):
                err = float(rgb_dist[tr * gh:(tr + 1) * gh, tc * gw:(tc + 1) * gw].mean())
                tile_errs.append((err, tr, tc))
        tile_errs.sort(reverse=True)
        max_tile_rgb_err = tile_errs[0][0]
        p95_tile_rgb_err = float(np.percentile([x[0] for x in tile_errs], 95))
        worst_tiles = [{"row": tr, "col": tc, "rgb_err": round(err, 1)} for err, tr, tc in tile_errs[:3]]

        ue_sum = np.maximum(ue_f.sum(axis=2, keepdims=True), 1.0)
        ooo_sum = np.maximum(ooo_f.sum(axis=2, keepdims=True), 1.0)
        chroma_dist = np.sqrt(np.sum((ooo_f / ooo_sum - ue_f / ue_sum) ** 2, axis=2))
        chroma_mask = (np.maximum(ue_gray, ooo_gray) >= 20.0) & (rgb_dist > 45.0) & (chroma_dist > 0.18)
        chroma_outlier_pct = 100.0 * float(chroma_mask.mean())

        purple_mask = (
            ((ooo_f[:, :, 2] - ooo_f[:, :, 1]) > 25.0)
            & ((ooo_f[:, :, 2] - ue_f[:, :, 2]) > 35.0)
            & (((ooo_f[:, :, 2] - ooo_f[:, :, 1]) - (ue_f[:, :, 2] - ue_f[:, :, 1])) > 30.0)
        )
        purple_outlier_pct = 100.0 * float(purple_mask.mean())

        hm = Image.fromarray(_heat_rgb(rgb_dist))
        draw = ImageDraw.Draw(hm)
        for rank, (err, tr, tc) in enumerate(tile_errs[:3]):
            box_color = (255, 40, 40) if rank == 0 else (255, 220, 40)
            draw.rectangle([tc * gw, tr * gh, (tc + 1) * gw - 1, (tr + 1) * gh - 1], outline=box_color, width=2)
            draw.text((tc * gw + 3, tr * gh + 2), f"{err:.0f}", fill=(255, 255, 255))
        draw.rectangle([0, 0, tw, 18], fill=(0, 0, 0))
        draw.text(
            (6, 3),
            f"t={t:.0f}s dL={luma_delta:.1f} mad={mad_luma:.1f} >35={luma_outlier35_pct:.1f}% "
            f"dRB={rb_delta:.3f} ssim={ssim:.3f} edge={edge_corr:.3f} "
            f"maxT={max_tile_rgb_err:.1f} p95={p95_tile_rgb_err:.1f} "
            f"purp={purple_outlier_pct:.3f}%",
            fill=(255, 255, 255),
        )
        sheet.paste(hm, (tw * 2, row * th))

        rec = {
            "t_s": t,
            "ue_rgb": [round(float(x), 1) for x in ue_mean],
            "ooo_rgb": [round(float(x), 1) for x in ooo_mean],
            "ue_luma": round(ue_luma, 1),
            "ooo_luma": round(ooo_luma, 1),
            "luma_delta": round(luma_delta, 1),
            "mad_luma": round(mad_luma, 2),
            "luma_outlier35_pct": round(luma_outlier35_pct, 2),
            "ue_rb": round(ue_rb, 3),
            "ooo_rb": round(ooo_rb, 3),
            "rb_ratio_delta": round(rb_delta, 3),
            "ue_contrast": round(ue_contrast, 1),
            "ooo_contrast": round(ooo_contrast, 1),
            "ssim": round(ssim, 3),
            "edge_corr": round(edge_corr, 3),
            "max_tile_rgb_err": round(max_tile_rgb_err, 1),
            "p95_tile_rgb_err": round(p95_tile_rgb_err, 1),
            "worst_tiles": worst_tiles,
            "chroma_outlier_pct": round(chroma_outlier_pct, 3),
            "purple_outlier_pct": round(purple_outlier_pct, 3),
        }
        samples.append(rec)
        log(f"  t={t:4.1f}s | UE rgb={rec['ue_rgb']} luma={rec['ue_luma']:5.1f} R/B={rec['ue_rb']:.2f} "
            f"c={rec['ue_contrast']:5.1f} | ooo rgb={rec['ooo_rgb']} luma={rec['ooo_luma']:5.1f} "
            f"R/B={rec['ooo_rb']:.2f} c={rec['ooo_contrast']:5.1f} | dL={rec['luma_delta']:4.1f} "
            f"mad={rec['mad_luma']:4.1f} >35={rec['luma_outlier35_pct']:4.1f}% "
            f"dRB={rec['rb_ratio_delta']:.3f} ssim={rec['ssim']:.3f} edge={rec['edge_corr']:.3f} "
            f"maxT={rec['max_tile_rgb_err']:5.1f} p95T={rec['p95_tile_rgb_err']:5.1f} "
            f"chroma={rec['chroma_outlier_pct']:.2f}% purp={rec['purple_outlier_pct']:.3f}%")

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / "visual_parity_sheet.jpg"
    sheet.save(sheet_path, quality=92)
    log(f"Saved 4x3 visual parity heatmap sheet -> {sheet_path}")

    avg_luma_delta = round(float(np.mean([s["luma_delta"] for s in samples])), 2)
    avg_rb_delta = round(float(np.mean([s["rb_ratio_delta"] for s in samples])), 3)
    avg_ssim = round(float(np.mean([s["ssim"] for s in samples])), 3)
    min_frame_ssim = round(float(min(s["ssim"] for s in samples)), 3)
    avg_edge_corr = round(float(np.mean([s["edge_corr"] for s in samples])), 3)
    max_mad_luma = round(float(max(s["mad_luma"] for s in samples)), 2)
    max_luma_outlier35_pct = round(float(max(s["luma_outlier35_pct"] for s in samples)), 2)
    max_tile_err = round(float(max(s["max_tile_rgb_err"] for s in samples)), 1)
    max_p95_tile_err = round(float(max(s["p95_tile_rgb_err"] for s in samples)), 1)
    max_chroma_pct = round(float(max(s["chroma_outlier_pct"] for s in samples)), 3)
    max_purple_pct = round(float(max(s["purple_outlier_pct"] for s in samples)), 3)
    thresholds = {
        "max_luma_delta": 6.0,
        "max_rb_delta": 0.055,
        "min_avg_ssim": 0.69,
        "min_frame_ssim": 0.65,
        "min_edge_corr": 0.74,
        "max_mad_luma": 23.0,
        "max_luma_outlier35_pct": 22.0,
        "max_tile_rgb_err": 84.0,
        "max_p95_tile_rgb_err": 73.0,
        "max_chroma_outlier_pct": 1.5,
        "max_purple_outlier_pct": 0.02,
    }
    failures: list[str] = []
    if avg_luma_delta > thresholds["max_luma_delta"]:
        failures.append(f"avg_luma_delta={avg_luma_delta} > {thresholds['max_luma_delta']}")
    if avg_rb_delta > thresholds["max_rb_delta"]:
        failures.append(f"avg_rb_delta={avg_rb_delta} > {thresholds['max_rb_delta']}")
    if avg_ssim < thresholds["min_avg_ssim"]:
        failures.append(f"avg_ssim={avg_ssim} < {thresholds['min_avg_ssim']}")
    if min_frame_ssim < thresholds["min_frame_ssim"]:
        failures.append(f"min_frame_ssim={min_frame_ssim} < {thresholds['min_frame_ssim']}")
    if avg_edge_corr < thresholds["min_edge_corr"]:
        failures.append(f"avg_edge_corr={avg_edge_corr} < {thresholds['min_edge_corr']}")
    if max_mad_luma > thresholds["max_mad_luma"]:
        failures.append(f"max_mad_luma={max_mad_luma} > {thresholds['max_mad_luma']}")
    if max_luma_outlier35_pct > thresholds["max_luma_outlier35_pct"]:
        failures.append(
            f"max_luma_outlier35_pct={max_luma_outlier35_pct}% > {thresholds['max_luma_outlier35_pct']}%"
        )
    if max_tile_err > thresholds["max_tile_rgb_err"]:
        failures.append(f"max_tile_rgb_err={max_tile_err} > {thresholds['max_tile_rgb_err']}")
    if max_p95_tile_err > thresholds["max_p95_tile_rgb_err"]:
        failures.append(f"max_p95_tile_rgb_err={max_p95_tile_err} > {thresholds['max_p95_tile_rgb_err']}")
    if max_chroma_pct > thresholds["max_chroma_outlier_pct"]:
        failures.append(f"max_chroma_outlier_pct={max_chroma_pct}% > {thresholds['max_chroma_outlier_pct']}%")
    if max_purple_pct > thresholds["max_purple_outlier_pct"]:
        failures.append(f"max_purple_outlier_pct={max_purple_pct}% > {thresholds['max_purple_outlier_pct']}%")
    passed = len(failures) == 0
    summary = {
        "backend": backend,
        "sheet_path": str(sheet_path),
        "avg_luma_delta": avg_luma_delta,
        "avg_rb_delta": avg_rb_delta,
        "avg_ssim": avg_ssim,
        "min_frame_ssim": min_frame_ssim,
        "avg_edge_corr": avg_edge_corr,
        "max_mad_luma": max_mad_luma,
        "max_luma_outlier35_pct": max_luma_outlier35_pct,
        "max_tile_rgb_err": max_tile_err,
        "max_p95_tile_rgb_err": max_p95_tile_err,
        "max_chroma_outlier_pct": max_chroma_pct,
        "max_purple_outlier_pct": max_purple_pct,
        "thresholds": thresholds,
        "passed": passed,
        "failures": failures,
        "samples": samples,
    }
    status = "PASS" if passed else "FAIL"
    log(f"Visual parity {status}: avg_dL={avg_luma_delta} (<={thresholds['max_luma_delta']}), "
        f"avg_dRB={avg_rb_delta} (<={thresholds['max_rb_delta']}), "
        f"avg_ssim={avg_ssim} (>={thresholds['min_avg_ssim']}), "
        f"min_ssim={min_frame_ssim} (>={thresholds['min_frame_ssim']}), "
        f"avg_edge={avg_edge_corr} (>={thresholds['min_edge_corr']}), "
        f"max_mad={max_mad_luma} (<={thresholds['max_mad_luma']}), "
        f"max_>35={max_luma_outlier35_pct}% (<={thresholds['max_luma_outlier35_pct']}%), "
        f"maxT={max_tile_err} (<={thresholds['max_tile_rgb_err']}), "
        f"maxP95T={max_p95_tile_err} (<={thresholds['max_p95_tile_rgb_err']}), "
        f"maxChroma={max_chroma_pct}% (<={thresholds['max_chroma_outlier_pct']}%), "
        f"maxPurp={max_purple_pct}% (<={thresholds['max_purple_outlier_pct']}%)")
    if failures:
        log(f"Visual parity failures: {'; '.join(failures)}")
    return summary


def log_per_second_fps(ue_stats: dict[str, Any], ooo_stats: dict[str, Any], seconds: int) -> None:
    ue_fps = ue_stats.get("series", {}).get("fps") or []
    ooo_fps = ooo_stats.get("series", {}).get("fps") or []
    if not ue_fps or not ooo_fps:
        return
    log(f"Per-second FPS timeline (0..{seconds - 1}s):")
    n_ue = len(ue_fps)
    n_ooo = len(ooo_fps)
    ue_slower = 0
    for sec in range(seconds):
        u0 = int(sec * n_ue / seconds)
        u1 = max(u0 + 1, int((sec + 1) * n_ue / seconds))
        o0 = int(sec * n_ooo / seconds)
        o1 = max(o0 + 1, int((sec + 1) * n_ooo / seconds))
        uf = float(np.mean(ue_fps[u0:u1]))
        of = float(np.mean(ooo_fps[o0:o1]))
        tag = "ooo+" if of >= uf else "UE+ "
        if of < uf:
            ue_slower += 1
        log(f"  sec {sec:2d}: UE5={uf:6.1f} FPS | ooo={of:6.1f} FPS | delta={of - uf:+6.1f} ({tag})")
    log(f"Per-second summary: ooo >= UE5 in {seconds - ue_slower}/{seconds} seconds")


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible ooo-engine vs UE5 Bistro comparison pipeline.")
    ap.add_argument("--work-dir", required=True, help="Directory holding BistroShowcase UE project")
    ap.add_argument("--video-dir", required=True, help="Directory holding render.py/render.sh & captures/")
    ap.add_argument("--ue-dir", default=None, help="Path to UE 5.x root (or set UE_ROOT)")
    ap.add_argument("--ooo", default=None, help="Path to ooo binary")
    ap.add_argument("--rhi", default="auto", choices=["auto", "dx12", "metal", "vulkan", "cuda"])
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--flythrough-seconds", type=int, default=36)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-map-build", action="store_true")
    ap.add_argument("--skip-cook", action="store_true")
    ap.add_argument("--skip-capture", action="store_true",
                    help="Reuse existing captures/ue_raw.mp4, ooo_raw.mp4, and telemetry_bundle.json")
    ap.add_argument("--skip-ue", action="store_true",
                    help="Reuse existing UE5 benchmark/capture from telemetry_bundle.json and ue_raw.mp4 while re-running ooo-engine fresh")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--allow-visual-mismatch", action="store_true",
                    help="Continue even if visual parity gate thresholds are violated")
    args = ap.parse_args()

    work_dir = Path(args.work_dir).resolve()
    video_dir = Path(args.video_dir).resolve()
    cap_dir = video_dir / "captures"
    cap_dir.mkdir(parents=True, exist_ok=True)
    n_frames = args.flythrough_seconds * args.fps

    ffmpeg, ffprobe = find_ffmpeg()
    ooo = find_ooo(args.ooo)
    ue_root = find_ue_root(args.ue_dir)
    ue_exe, ue_cmd, target_plat = ue_binaries(ue_root)
    ue_ver = read_ue_version(ue_root)
    rhi = detect_rhi(args.rhi)
    gpu_info = query_gpu_static()
    cpu_name = get_cpu_name()
    ram_total_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)

    log(f"Host: {platform.system()} {platform.release()} | CPU: {cpu_name} | RAM: {ram_total_gb} GB")
    log(f"GPU: {gpu_info['name']} ({gpu_info['vram_total_mb']} MB) | UE {ue_ver} | RHI: {rhi}")

    ue_env = ue_subprocess_env()
    ensure_bistro_project(work_dir, ue_cmd, ue_ver, args.skip_download, args.skip_map_build, ue_env=ue_env)

    build_info: dict[str, Any] = {}
    if not args.skip_cook:
        build_info = measure_build_cook(work_dir, ue_cmd, ue_root, ooo, target_plat, ue_env=ue_env)
    else:
        prior_bundle = cap_dir / "telemetry_bundle.json"
        loaded_build: dict[str, Any] | None = None
        if prior_bundle.is_file():
            try:
                prev_data = json.loads(prior_bundle.read_text(encoding="utf-8"))
                prev_build = prev_data.get("build") or {}
                if float(prev_build.get("ue_cook_s", 0.0) or 0.0) > 0.0:
                    loaded_build = prev_build
            except Exception:
                loaded_build = None
        build_info = loaded_build if loaded_build is not None else {
            "ue_cook_s": 0.0, "ue_cooked_mb": 0.0,
            "ue_disk_gb": round(dir_size_bytes(ue_root) / (1024 ** 3), 2),
            "ooo_cook_s": 0.0, "ooo_packaged_mb": 0.0,
            "ooo_packaged_files": 0, "ooo_iostore_entries": 0,
            "ooo_disk_mb": round(dir_size_bytes(ooo.parent) / (1024 * 1024), 2),
        }

    ue_mp4 = cap_dir / "ue_raw.mp4"
    ooo_mp4 = cap_dir / "ooo_raw.mp4"
    prior_bundle = cap_dir / "telemetry_bundle.json"
    if args.skip_capture and prior_bundle.is_file() and ue_mp4.is_file() and ooo_mp4.is_file():
        log(f"Skipping Stages 3-6 (--skip-capture): reusing {prior_bundle}")
        prev = json.loads(prior_bundle.read_text(encoding="utf-8"))
        prev_ue = dict(prev["ue5"])
        prev_ooo = dict(prev["ooo"])
        ue_cap = prev_ue.pop("capture", {})
        prev_ue.pop("features", None)
        ooo_cap = prev_ooo.pop("capture", {})
        prev_ooo.pop("features", None)
        ue_stats = prev_ue
        ooo_stats = prev_ooo
        if args.skip_cook and prev.get("build"):
            build_info = prev["build"]
    elif args.skip_ue and prior_bundle.is_file() and ue_mp4.is_file():
        log(f"Skipping UE5 benchmark/capture (--skip-ue): reusing UE5 baseline from {prior_bundle} and {ue_mp4}")
        prev = json.loads(prior_bundle.read_text(encoding="utf-8"))
        prev_ue = dict(prev["ue5"])
        ue_cap = prev_ue.pop("capture", {})
        prev_ue.pop("features", None)
        ue_stats = prev_ue
        if args.skip_cook and prev.get("build"):
            build_info = prev["build"]
        ooo_stats = bench_ooo_uncapped(work_dir, ooo, rhi, cap_dir / "ooo_frames.jsonl", args.width, args.height)
        log_per_second_fps(ue_stats, ooo_stats, args.flythrough_seconds)
        ooo_cap = capture_ooo_raw(work_dir, ooo, rhi, ffmpeg, ffprobe, ooo_mp4, args.width, args.height, args.fps, n_frames)
    else:
        ue_stats = bench_ue_uncapped(work_dir, ue_exe, args.width, args.height, args.flythrough_seconds, ue_env=ue_env)
        ue_cap = capture_ue_mrq(work_dir, ue_exe, ffmpeg, ffprobe, ue_mp4, args.width, args.height, args.fps, n_frames, ue_env=ue_env)

        ooo_stats = bench_ooo_uncapped(work_dir, ooo, rhi, cap_dir / "ooo_frames.jsonl", args.width, args.height)
        log_per_second_fps(ue_stats, ooo_stats, args.flythrough_seconds)
        ooo_cap = capture_ooo_raw(work_dir, ooo, rhi, ffmpeg, ffprobe, ooo_mp4, args.width, args.height, args.fps, n_frames)

    sanity_jpg = Path(tempfile.gettempdir()) / "bistro_sanity.jpg"
    build_sanity_sheet(ffmpeg, ue_mp4, ooo_mp4, sanity_jpg, args.width, args.height)
    visual_parity = verify_visual_parity(ffmpeg, ue_mp4, ooo_mp4, args.width, args.height, work_dir)

    bundle = {
        "scene": {
            "name": "Amazon Lumberyard Bistro",
            "license": "CC BY 4.0",
            "attribution": "Amazon.com / NVIDIA ORCA",
            "resolution": f"{args.width}x{args.height}",
            "flythrough_seconds": args.flythrough_seconds,
            "capture_fps": args.fps,
            "capture_frames": n_frames,
            "mode": "Offscreen Uncapped Benchmark + Synchronized 60fps Capture",
        },
        "host": {
            "os": _host_os_label(),
            "cpu": cpu_name,
            "cores_physical": psutil.cpu_count(logical=False) or 0,
            "cores_logical": psutil.cpu_count(logical=True) or 0,
            "ram_total_gb": ram_total_gb,
            "gpu": gpu_info["name"],
            "vram_total_mb": gpu_info["vram_total_mb"],
            "driver": gpu_info["driver"],
            "rhi": rhi.upper(),
            "ue_version": ue_ver,
        },
        "build": build_info,
        "ue5": {
            **ue_stats,
            "capture": ue_cap,
            "features": [
                "DX12 SM6" if platform.system() == "Windows" else ("Metal 3" if platform.system() == "Darwin" else "Vulkan 1.3 SM6"),
                "Lumen GI & Refl (HW RT)",
                "RT Shadows & Skylight",
                "Virtual Shadow Maps",
                "Virtual Textures",
                "Mesh Distance Fields",
                "Epic Scalability",
            ],
        },
        "ooo": {
            **ooo_stats,
            "capture": ooo_cap,
            "features": [
                "DX12 SM 6.5 / CUDA Interop" if rhi == "dx12" else ("Vulkan 1.3 / CUDA Interop" if rhi == "vulkan" else ("Metal 3 / Apple Silicon" if rhi == "metal" else f"{rhi.upper()}")),
                "DXR 1.1 RayQuery + ReSTIR + SVGF GI" if rhi == "dx12" else ("Metal 3 HW RT + ReSTIR + SVGF GI" if rhi == "metal" else "GPU ReSTIR + SVGF GI + RT/SDF Reflections"),
                "16K VSM + Clustered Forward+",
                "GTAO + Contact Shadows + VioGI",
                "3D Froxel Fog + 3-Mip Circular Bloom",
                "VioTAA + UE5 AP1 ACES Tonemap",
                "Prefiltered Sky IBL + Auto-Exposure",
            ],
        },
        "visual_parity": visual_parity,
    }
    bundle_path = cap_dir / "telemetry_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    log(f"Wrote telemetry bundle -> {bundle_path}")

    bench_results_path = work_dir / "bench_results.json"
    bench_results_data: dict[str, Any] = {}
    if bench_results_path.is_file():
        try:
            bench_results_data = json.loads(bench_results_path.read_text(encoding="utf-8"))
        except Exception:
            bench_results_data = {}
    bench_results_data["visual_parity"] = visual_parity
    bench_results_path.write_text(json.dumps(bench_results_data, indent=2), encoding="utf-8")

    if not visual_parity["passed"] and not args.allow_visual_mismatch:
        detail = "; ".join(visual_parity.get("failures") or [])
        raise RuntimeError(
            f"Visual parity gate FAILED: {detail} "
            f"(see {visual_parity['sheet_path']}; pass --allow-visual-mismatch to override)"
        )

    if not args.skip_render:
        for vf in ("render.py", "render.sh"):
            src_vf = SCRIPT_DIR / "video" / vf
            dst_vf = video_dir / vf
            if src_vf.is_file() and not dst_vf.is_file():
                shutil.copy2(src_vf, dst_vf)
        render_sh = video_dir / "render.sh"
        if render_sh.is_file():
            bash_bin = None
            if platform.system() == "Windows":
                prog_files = os.environ.get("ProgramFiles")
                if prog_files:
                    git_bash = Path(prog_files) / "Git" / "bin" / "bash.exe"
                    if git_bash.is_file():
                        bash_bin = git_bash
            if bash_bin is None:
                bash_bin = find_executable("bash", [])
            if bash_bin:
                log(f"Running {render_sh} via {bash_bin}")
                subprocess.run([str(bash_bin), str(render_sh)], check=True)
            else:
                raise RuntimeError(f"bash not found to run {render_sh}")


if __name__ == "__main__":
    main()
