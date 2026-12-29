"""Best-effort, explicit hardware/software inventory for experiment receipts."""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil


def _cpu_model():
    value = platform.processor().strip()
    if value:
        return value
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except Exception:
            pass
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3).strip()
        except Exception:
            pass
    return "unavailable"


def _nvidia_smi(query, timeout=5):
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        raw = subprocess.check_output([exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"], text=True, timeout=timeout)
        return [line.strip() for line in raw.splitlines() if line.strip()]
    except Exception as exc:
        return {"unavailable": str(exc)}


def _git_metadata(root):
    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
        except Exception:
            return None
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain") if commit else None
    return {"commit": commit, "branch": git("branch", "--show-current") if commit else None,
            "working_tree_clean": (status == "") if status is not None else None}


def _clock_metadata():
    now = datetime.now().astimezone()
    result = {
        "utc_now": datetime.now(timezone.utc).isoformat(),
        "local_timezone": str(now.tzinfo),
        "utc_offset_seconds": int(now.utcoffset().total_seconds()) if now.utcoffset() else None,
        "ntp_sync_status": "unknown",
        "ntp_source": None,
        "last_successful_sync": None,
        "raw_status": None,
    }
    if sys.platform == "win32" and shutil.which("w32tm"):
        try:
            raw = subprocess.check_output(["w32tm", "/query", "/status"], text=True,
                                          stderr=subprocess.STDOUT, timeout=5)
            result["raw_status"] = raw.strip()
            fields = {}
            for line in raw.splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    fields[key.strip().lower()] = value.strip()
            source = fields.get("source")
            last_sync = fields.get("last successful sync time")
            result["ntp_source"] = source
            result["last_successful_sync"] = last_sync
            if source and source.lower() not in {"local cmos clock", "free-running system clock", "unspecified"} and last_sync:
                result["ntp_sync_status"] = "synchronized"
            elif source:
                result["ntp_sync_status"] = "unsynchronized"
        except Exception as exc:
            result["raw_status"] = f"w32tm query failed: {type(exc).__name__}: {exc}"
    elif sys.platform.startswith("linux") and shutil.which("timedatectl"):
        try:
            raw = subprocess.check_output(["timedatectl", "show", "--property=NTPSynchronized",
                                           "--property=Timezone"], text=True,
                                          stderr=subprocess.STDOUT, timeout=5)
            result["raw_status"] = raw.strip()
            fields = dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)
            if fields.get("NTPSynchronized", "").lower() == "yes":
                result["ntp_sync_status"] = "synchronized"
                result["ntp_source"] = "system time service (timedatectl; server not exposed)"
            elif fields.get("NTPSynchronized", "").lower() == "no":
                result["ntp_sync_status"] = "unsynchronized"
            result["local_timezone"] = fields.get("Timezone") or result["local_timezone"]
            if shutil.which("chronyc"):
                chrony = subprocess.check_output(["chronyc", "tracking"], text=True,
                                                 stderr=subprocess.STDOUT, timeout=5)
                result["raw_status"] += "\nchronyc tracking:\n" + chrony.strip()
                for line in chrony.splitlines():
                    if line.lower().startswith("reference id"):
                        result["ntp_source"] = line.split(":", 1)[1].strip()
                    elif line.lower().startswith("ref time"):
                        result["last_successful_sync"] = line.split(":", 1)[1].strip()
        except Exception as exc:
            result["raw_status"] = f"timedatectl query failed: {type(exc).__name__}: {exc}"
    return result


def collect_hardware():
    vm = psutil.virtual_memory()
    freq = psutil.cpu_freq()
    try:
        from numba import get_num_threads, config as numba_config
        numba_threads_active = int(get_num_threads())
        numba_threads_max = int(numba_config.NUMBA_NUM_THREADS)
    except Exception:
        numba_threads_active = numba_threads_max = None
    gpus = _nvidia_smi("name,memory.total,driver_version")
    cuda = None
    try:
        from ..eva.windows_dll import configure_conda_dll_search
        configure_conda_dll_search()
        from numba import cuda as numba_cuda
        if numba_cuda.is_available():
            device = numba_cuda.get_current_device()
            name = device.name.decode("utf-8", errors="replace") if isinstance(device.name, bytes) else str(device.name)
            try:
                free_bytes, total_bytes = numba_cuda.current_context().get_memory_info()
            except Exception:
                free_bytes = total_bytes = None
            cuda = {
                "available": True,
                "implementation": "numba-cuda",
                "device_name": name,
                "compute_capability": list(device.compute_capability),
                "free_memory_bytes_at_capture": int(free_bytes) if free_bytes is not None else None,
                "total_memory_bytes": int(total_bytes) if total_bytes is not None else None,
            }
        else:
            cuda = {"available": False, "implementation": "numba-cuda",
                    "reason": "Numba reports no usable CUDA device"}
    except Exception as exc:
        cuda = {"available": False, "implementation": "numba-cuda", "reason": str(exc)}
    return {
        "schema_version": 1,
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "clock": _clock_metadata(),
        "machine_id": platform.node(),
        "platform": {"system": platform.system(), "release": platform.release(),
                     "version": platform.version(), "machine": platform.machine(),
                     "python_implementation": platform.python_implementation()},
        "cpu": {"model": _cpu_model(), "physical_cores": psutil.cpu_count(logical=False),
                "logical_cores": psutil.cpu_count(logical=True),
                "numba_threads_active": numba_threads_active,
                "numba_threads_max": numba_threads_max,
                "frequency_current_mhz": getattr(freq, "current", None),
                "frequency_max_mhz": getattr(freq, "max", None)},
        "memory": {"total_bytes": int(vm.total), "available_at_capture_bytes": int(vm.available)},
        "gpu": {"nvidia_smi": gpus, "cuda_runtime": cuda},
        "storage": {"cwd": os.getcwd(), "cwd_free_bytes": int(shutil.disk_usage(os.getcwd()).free)},
        "environment_variables": {k: os.environ.get(k) for k in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "CUDA_VISIBLE_DEVICES")},
    }


def _collect_conda_explicit_lock():
    """Return the exact explicit Conda package lock for the active environment."""
    prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    conda_command = (
        os.environ.get("CONDA_EXE")
        or os.environ.get("HYPERPLANE_SWEEP_CONDA_BAT")
        or shutil.which("conda")
    )
    if not conda_command:
        return None, "Conda executable was not discoverable in this process"
    if str(conda_command).lower().endswith((".bat", ".cmd")):
        command = [
            "cmd.exe", "/d", "/c",
            f'call "{conda_command}" list --explicit --prefix "{prefix}"',
        ]
    else:
        command = [str(conda_command), "list", "--explicit", "--prefix", str(prefix)]
    try:
        raw = subprocess.check_output(
            command, text=True, stderr=subprocess.STDOUT, timeout=30
        )
        lines = raw.splitlines()
        marker_index = lines.index("@EXPLICIT")
        lock = "\n".join(lines[marker_index:]) + "\n"
        return lock, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def collect_environment(repository_root, source_fingerprint=None):
    wanted = ("numpy", "scipy", "numba", "PyYAML", "threadpoolctl", "psutil", "matplotlib", "numba-cuda")
    versions = {}
    for name in wanted:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        import numpy as np
        import scipy
        import numba
        import threadpoolctl
        threadpools = threadpoolctl.threadpool_info()
        runtime = {"numpy": np.__version__, "scipy": scipy.__version__, "numba": numba.__version__}
    except Exception as exc:
        threadpools = {"unavailable": str(exc)}
        runtime = {}
    all_distributions = sorted(
        [{"name": d.metadata.get("Name", "unknown"), "version": d.version}
         for d in importlib.metadata.distributions()],
        key=lambda x: (x["name"].lower(), x["version"]),
    )
    try:
        raw_pip_freeze = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True,
            stderr=subprocess.STDOUT, timeout=20
        )
        root_text = str(Path(repository_root).resolve()).replace("\\", "/").lower()
        kept_lines = []
        excluded_project_lines = []
        for line in raw_pip_freeze.splitlines():
            normalized = line.strip().lower().replace("\\", "/")
            is_local_project = (
                normalized.startswith("-e ") and ("hyperplane-sweep" in normalized or root_text in normalized)
            ) or normalized.startswith("hyperplane-sweep @") or normalized.startswith("hyperplane-sweep==")
            if is_local_project:
                excluded_project_lines.append(line)
            elif line.strip():
                kept_lines.append(line.strip())
        pip_freeze = "\n".join(kept_lines) + ("\n" if kept_lines else "")
    except Exception as exc:
        excluded_project_lines = []
        pip_freeze = f"# pip freeze unavailable: {type(exc).__name__}: {exc}\n"
    import hashlib
    pip_freeze_sha256 = hashlib.sha256(pip_freeze.encode("utf-8")).hexdigest()
    conda_explicit_lock, conda_lock_error = _collect_conda_explicit_lock()
    conda_explicit_lock_sha256 = (
        hashlib.sha256(conda_explicit_lock.encode("utf-8")).hexdigest()
        if conda_explicit_lock is not None else None
    )
    project_hashes = {}
    for filename in (
        "pyproject.toml", "environment.yml", "environment.pcag103a13.yml",
        "configs/protocol.yaml",
    ):
        path = Path(repository_root) / filename
        if path.is_file():
            import hashlib
            project_hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "schema_version": 1,
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": {"version": sys.version, "executable": sys.executable},
        "platform": platform.platform(),
        "distributions": versions,
        "all_installed_distributions": all_distributions,
        "pip_freeze": pip_freeze,
        "pip_freeze_sha256": pip_freeze_sha256,
        "pip_freeze_excluded_local_project_lines": excluded_project_lines,
        "conda_explicit_lock": conda_explicit_lock,
        "conda_explicit_lock_sha256": conda_explicit_lock_sha256,
        "conda_explicit_lock_error": conda_lock_error,
        "project_file_sha256": project_hashes,
        "runtime": runtime,
        "threadpools": threadpools,
        "git": _git_metadata(repository_root),
        "source_fingerprint_sha256": source_fingerprint,
    }


class ResourceMonitor:
    """Sample process RSS, system availability, CPU utilization and NVIDIA VRAM."""
    def __init__(self, interval_seconds=1.0):
        self.interval_seconds = float(interval_seconds)
        self.process = psutil.Process()
        self._stop = threading.Event()
        self._thread = None
        self.peak_rss_bytes = 0
        self.min_system_available_bytes = None
        self.peak_cpu_percent = 0.0
        self.peak_vram_bytes = None
        self.peak_gpu_utilization_percent = None
        self.gpu_utilization_samples = []
        self.samples = 0
        self.errors = []

    def _sample(self):
        while not self._stop.is_set():
            try:
                rss = int(self.process.memory_info().rss)
                available = int(psutil.virtual_memory().available)
                cpu = float(self.process.cpu_percent(interval=None))
                self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
                self.min_system_available_bytes = available if self.min_system_available_bytes is None else min(self.min_system_available_bytes, available)
                self.peak_cpu_percent = max(self.peak_cpu_percent, cpu)
                gpu = _nvidia_smi("memory.used,utilization.gpu", timeout=1.0)
                if isinstance(gpu, list) and gpu:
                    memory_values = []
                    utilization_values = []
                    for line in gpu:
                        fields = [part.strip() for part in line.split(",")]
                        if fields and fields[0].lower() not in {"[not supported]", "n/a"}:
                            try:
                                memory_values.append(float(fields[0]))
                            except (ValueError, TypeError):
                                pass
                        if len(fields) > 1 and fields[1].lower() not in {"[not supported]", "n/a"}:
                            try:
                                utilization_values.append(float(fields[1]))
                            except (ValueError, TypeError):
                                pass
                    if memory_values:
                        total = int(sum(memory_values) * 1024 * 1024)
                        self.peak_vram_bytes = total if self.peak_vram_bytes is None else max(self.peak_vram_bytes, total)
                    if utilization_values:
                        sample = max(utilization_values)
                        self.gpu_utilization_samples.append(sample)
                        self.peak_gpu_utilization_percent = (
                            sample if self.peak_gpu_utilization_percent is None
                            else max(self.peak_gpu_utilization_percent, sample)
                        )
                self.samples += 1
            except Exception as exc:
                self.errors.append(str(exc))
            self._stop.wait(self.interval_seconds)

    def start(self):
        self.process.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._sample, name="hyperplane-sweep-resource-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_seconds * 2))
        return {
            "sampling_interval_seconds": self.interval_seconds,
            "samples": self.samples,
            "peak_process_rss_bytes": self.peak_rss_bytes,
            "minimum_system_available_bytes": self.min_system_available_bytes,
            "peak_process_cpu_percent": self.peak_cpu_percent,
            "peak_observed_nvidia_vram_bytes_all_devices": self.peak_vram_bytes,
            "peak_observed_gpu_utilization_percent": self.peak_gpu_utilization_percent,
            "mean_observed_gpu_utilization_percent": (
                sum(self.gpu_utilization_samples) / len(self.gpu_utilization_samples)
                if self.gpu_utilization_samples else None
            ),
            "gpu_utilization_samples": len(self.gpu_utilization_samples),
            "sampling_errors": self.errors,
            "note": "GPU utilization and VRAM are system-wide nvidia-smi samples, not per-process attribution. CUDA event timing in EVA receipts is the per-sweep device-work measurement.",
        }
