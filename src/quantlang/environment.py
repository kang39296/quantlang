import importlib.metadata
import platform
import shutil
import subprocess
import sys

from . import ROOT
from .io import atomic_json


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=30)
        return {"command": args, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as e:
        return {"command": args, "error": str(e)}


def snapshot():
    result = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "disk": dict(zip(("total", "used", "free"), shutil.disk_usage(ROOT))),
              "commands": [command(c) for c in [
                  ["nvidia-smi"], ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free,memory.used,compute_cap", "--format=csv"],
                  ["free", "-h"], ["df", "-h", str(ROOT)], ["nvcc", "--version"],
                  ["git", "rev-parse", "HEAD"]]],
              "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}
    try:
        import torch
        result["torch"] = {"version": torch.__version__, "cuda_runtime": torch.version.cuda,
                           "cuda_available": torch.cuda.is_available()}
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            result["torch"].update(gpu=torch.cuda.get_device_name(), free=free, total=total,
                                   capability=torch.cuda.get_device_capability())
            x = torch.ones((128, 128), device="cuda", dtype=torch.float16)
            result["torch"]["fp16_matmul_mean"] = float((x @ x).mean())
    except Exception as e:
        result["torch_error"] = str(e)
    return result


def preflight():
    result = snapshot()
    atomic_json(ROOT / "manifests/environment.json", result)
    if not (ROOT / "manifests/environment-initial.json").exists():
        atomic_json(ROOT / "manifests/environment-initial.json", result)
    lock = ROOT / "requirements.lock.txt"
    if not lock.exists():
        # Only initialize a lock from a successful freeze. Receiving hosts are
        # recorded in environment.json, including their installed packages.
        freeze = command([sys.executable, "-m", "pip", "freeze", "--exclude-editable"])
        if freeze.get("returncode") == 0 and freeze.get("stdout", "").strip():
            try:
                with lock.open("x") as stream:
                    stream.write(freeze["stdout"])
            except FileExistsError:
                pass
    print(result.get("torch", result.get("torch_error")), flush=True)
    return result
