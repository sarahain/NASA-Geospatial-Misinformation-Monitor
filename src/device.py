"""Compute-device selection: CUDA, Apple MPS or CPU.

    resolve_device()            # honours NLP_DEVICE, default "auto"
    resolve_device("cuda")      # explicit; raises if the device is not present

``auto`` prefers CUDA, then MPS, then CPU. An explicit request never falls back
silently: a GPU job that lands on a node without a GPU should fail loudly.
"""
import os
import platform

CHOICES = ("auto", "cuda", "mps", "cpu")


def available_devices():
    out = {"cpu": True, "cuda": False, "mps": False, "cuda_count": 0, "torch": None}
    try:
        import torch
    except Exception:  # noqa: BLE001 - torch is optional (requirements-core has none)
        return out
    out["torch"] = torch.__version__
    out["cuda"] = bool(torch.cuda.is_available())
    out["cuda_count"] = torch.cuda.device_count() if out["cuda"] else 0
    mps = getattr(torch.backends, "mps", None)
    out["mps"] = bool(mps and mps.is_available())
    return out


def resolve_device(requested=None):
    requested = (requested or os.environ.get("NLP_DEVICE") or "auto").strip().lower()
    if requested not in CHOICES:
        raise ValueError(f"unknown device {requested!r}; choose one of {CHOICES}")
    avail = available_devices()
    if requested == "auto":
        return "cuda" if avail["cuda"] else "mps" if avail["mps"] else "cpu"
    if not avail[requested]:
        raise RuntimeError(f"device '{requested}' requested but not available "
                           f"(cuda={avail['cuda']}, mps={avail['mps']}, torch={avail['torch']})")
    return requested


def select_device(requested=None, fallback=True):
    """(device, note). With ``fallback`` an accelerator that is requested but
    not present degrades to CPU and the note says so; used by interactive and
    local runs. Batch jobs that must not run on the wrong hardware call
    ``resolve_device`` instead."""
    try:
        dev = resolve_device(requested)
        return dev, f"using {dev}"
    except RuntimeError as exc:
        if not fallback:
            raise
        return "cpu", f"fell back to cpu: {exc}"


def hardware_summary():
    """Hardware description stored with every experiment/benchmark record."""
    avail = available_devices()
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "cpu_count": os.cpu_count(), "torch": avail["torch"], "cuda": avail["cuda"],
            "cuda_count": avail["cuda_count"], "mps": avail["mps"],
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK")}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:  # noqa: BLE001
        info["ram_gb"] = None
    if avail["cuda"]:
        import torch
        info["gpus"] = [{"name": torch.cuda.get_device_name(i),
                         "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1)}
                        for i in range(avail["cuda_count"])]
    return info


def gpu_memory_mb(device):
    """Currently allocated accelerator memory in MB (None on CPU)."""
    try:
        import torch
        if device == "cuda":
            return round(torch.cuda.max_memory_allocated() / 1e6, 1)
        if device == "mps":
            return round(torch.mps.driver_allocated_memory() / 1e6, 1)
    except Exception:  # noqa: BLE001
        pass
    return None


def worker_count(requested=None):
    """Worker processes to use: explicit value, else the Slurm allocation, else
    all local cores."""
    if requested:
        return max(1, int(requested))
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit():
        return max(1, int(slurm))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)
