"""Cross-platform hardware profiling and tier classification."""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from dataclasses import dataclass, field


def classify_tier(gpu_vram_gb: float | None) -> str:
    """Map detected GPU VRAM in GB to one of the 3 Hive AI model tiers."""
    if gpu_vram_gb is None or gpu_vram_gb < 5.5:
        return "cpu"
    if gpu_vram_gb < 15.0:
        return "gpu-mid"
    return "gpu-high"


def _detect_ram_gb() -> float | None:
    """Detect total physical RAM in GB without external dependencies."""
    system = platform.system()
    if system == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            return None
    else:
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 2)
        except Exception:
            return None
    return None


@dataclass
class HardwareProfile:
    """Detected compute profile used to recommend a model tier."""

    os_name: str
    cpu_cores: int
    ram_gb: float | None
    gpu_name: str | None
    gpu_vram_gb: float | None
    cuda_available: bool
    recommended_tier: str
    detection_notes: list[str] = field(default_factory=list)


def detect_hardware() -> HardwareProfile:
    """Inspect CPU, RAM, and NVIDIA GPU/CUDA availability safely."""
    notes: list[str] = []
    os_name = f"{platform.system()} {platform.release()}"
    cpu_cores = os.cpu_count() or 1
    ram_gb = _detect_ram_gb()
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    cuda_available = False

    # 1. Try PyTorch CUDA inspection if torch is installed.
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            cuda_available = True
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
        else:
            notes.append("PyTorch installed without active CUDA device.")
    except ImportError:
        notes.append("PyTorch not installed; checking nvidia-smi directly.")
    except Exception as exc:
        notes.append(f"PyTorch CUDA check failed: {exc}")

    # 2. Fallback to nvidia-smi if GPU info wasn't obtained from PyTorch.
    if gpu_vram_gb is None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 2:
                    gpu_name = parts[0]
                    vram_mb = float(parts[1])
                    gpu_vram_gb = round(vram_mb / 1024.0, 2)
                    cuda_available = True
            else:
                stderr = proc.stderr.strip() or proc.stdout.strip()
                if stderr:
                    notes.append(f"nvidia-smi unavailable: {stderr}")
        except FileNotFoundError:
            notes.append("nvidia-smi not found on PATH; assuming CPU-only.")
        except Exception as exc:
            notes.append(f"nvidia-smi probe skipped: {exc}")

    recommended = classify_tier(gpu_vram_gb)
    return HardwareProfile(
        os_name=os_name,
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        cuda_available=cuda_available,
        recommended_tier=recommended,
        detection_notes=notes,
    )
