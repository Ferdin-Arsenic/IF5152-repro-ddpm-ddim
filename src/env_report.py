"""E0: record the software/hardware environment of a run as JSON."""
import argparse
import json
import platform
import shutil
import subprocess
from pathlib import Path

import diffusers
import torch
import torch_fidelity


def env_info():
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "diffusers": diffusers.__version__,
        "torch_fidelity": torch_fidelity.__version__,
        "gpu": None,
        "vram_gb": None,
        "driver": None,
        "disk_free_gb": round(shutil.disk_usage(".").free / 1e9, 1),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, vram_gb=round(p.total_memory / 1e9, 1))
        try:
            info["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/env.json")
    args = ap.parse_args()
    info = env_info()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
