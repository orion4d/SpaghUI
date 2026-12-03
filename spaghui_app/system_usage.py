"""System CPU, memory and optional NVIDIA GPU measurements."""

import shutil
import subprocess
from threading import Lock
from time import monotonic

import psutil


NVIDIA_SMI = shutil.which("nvidia-smi")
GPU_LOCK = Lock()
gpu_sample = (0, None, None)


def hardware_summary():
    ram = psutil.virtual_memory().total / 2**30
    yield f"System · {psutil.cpu_count()} logical CPUs · {ram:.1f} GiB RAM"
    if NVIDIA_SMI is None:
        return
    try:
        report = subprocess.run([NVIDIA_SMI, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True, timeout=2,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return
    for line in report.stdout.splitlines():
        yield f"GPU · {line.strip()}"


def gpu_usage():
    global gpu_sample
    if NVIDIA_SMI is None:
        return None, None
    with GPU_LOCK:
        now = monotonic()
        sampled, gpu, vram = gpu_sample
        if sampled and now - sampled < 2:
            return gpu, vram
        try:
            result = subprocess.run(
                [NVIDIA_SMI, "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=True, timeout=1.5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            devices = [tuple(float(value.strip()) for value in line.split(",")) for line in result.stdout.splitlines()]
            gpu = max(device[0] for device in devices)
            vram = sum(device[1] for device in devices) / sum(device[2] for device in devices) * 100
        except (ValueError, ZeroDivisionError, IndexError, OSError, subprocess.SubprocessError):
            gpu = vram = None
        gpu_sample = now, gpu, vram
        return gpu, vram


def system_usage():
    cpu = psutil.cpu_percent(interval=.1)
    gpu, vram = gpu_usage()
    return {"cpu": cpu, "ram": psutil.virtual_memory().percent, "gpu": gpu, "vram": vram}
