"""Best-effort hardware capability detection; unavailable values stay explicit."""
import os
import platform
import socket
import subprocess
import uuid

import psutil
import torch


def _command(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def detect_hardware():
    cpu = platform.processor() or platform.uname().processor or None
    if not cpu and platform.system() == "Windows":
        cpu = os.environ.get("PROCESSOR_IDENTIFIER")
    providers = []
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
    except Exception:
        providers = ["PyTorch CUDA"] if torch.cuda.is_available() else ["PyTorch CPU"]
    android = _command(["getprop", "ro.build.version.release"]) if platform.system() == "Linux" else None
    total = psutil.virtual_memory().total
    return {
        "device_id": str(uuid.uuid5(uuid.NAMESPACE_DNS, socket.gethostname())),
        "device_family": platform.system() + ":" + platform.machine(),
        "processor": cpu or "unavailable", "cpu_cores": os.cpu_count(),
        "cpu_frequency_mhz": (psutil.cpu_freq().current if psutil.cpu_freq() else None),
        "ram_total": total, "ram_available": psutil.virtual_memory().available,
        "gpu_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable",
        "npu_available": None, "npu_status": "unsupported_or_unavailable",
        "execution_providers": providers,
        "device_architecture": platform.machine() or "unavailable",
        "android_version": android or "not_android_or_unavailable",
    }
