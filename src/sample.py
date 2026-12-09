"""E1: sample CIFAR-10 images from the pretrained DDPM with a DDPM (sigma-hat) or DDIM sampler.

Output dir holds part_XXXXX.npz (uint8 NHWC images + measured seconds) and meta.json.
Re-running the same command skips finished parts, so a dropped Colab session can resume.

  python -m src.sample --sampler ddim --steps 50 --eta 0 --n 50000 --out /content/drive/.../ddim_S50_eta0
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler, DDPMScheduler, UNet2DModel

from src.ddim_manual import ddim_sample

MODEL_ID = "google/ddpm-cifar10-32"
MODEL_REV = "267b167dc01f0e4e61923ea244e8b988f84deb80"  # HF commit, pinned so results stay reproducible


def load_unet(device, path=None):
    m = UNet2DModel.from_pretrained(path) if path else UNet2DModel.from_pretrained(MODEL_ID, revision=MODEL_REV)
    return m.to(device).eval()


def make_scheduler(sampler, spacing="leading", clip_sample=None):
    """sampler='ddpm' -> DDPM ancestral step with sigma^2 = beta (fixed_large), the DDIM paper's sigma-hat row.
    sampler='ddim' -> DDIM step; eta is passed per step.
    Defaults follow the official code bases: DDPM clips x0 to [-1, 1], DDIM does not."""
    base = DDPMScheduler.from_pretrained(MODEL_ID, revision=MODEL_REV)  # linear betas 1e-4..0.02, T=1000, fixed_large
    if sampler == "ddpm":
        clip = True if clip_sample is None else clip_sample
        return DDPMScheduler.from_config(base.config, timestep_spacing=spacing, clip_sample=clip)
    clip = False if clip_sample is None else clip_sample
    return DDIMScheduler.from_config(base.config, timestep_spacing=spacing, clip_sample=clip,
                                     set_alpha_to_one=True, steps_offset=0)


def quad_timesteps(S, T=1000):
    # DDIM paper App. D.2 uses quadratic tau for CIFAR-10; formula from ermongroup/ddim, skip_type="quad"
    return [int(s) for s in np.linspace(0, np.sqrt(T * 0.8), S) ** 2]


@torch.no_grad()
def run_sampler(unet, sched, x, eta=0.0, generator=None):
    kw = {"eta": eta} if isinstance(sched, DDIMScheduler) else {}
    for t in sched.timesteps:
        eps = unet(x, t).sample
        x = sched.step(eps, t, x, generator=generator, **kw).prev_sample
    return x


def initial_noise(seed, chunk, b):
    # CPU generator: same x_T on any device, and same x_T for every (sampler, S) with the same seed/chunk
    g = torch.Generator().manual_seed(seed * 100_000 + chunk)
    return torch.randn(b, 3, 32, 32, generator=g), g


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def load_samples(out_dir, n=None):
    parts = sorted(Path(out_dir).glob("part_*.npz"))
    imgs = np.concatenate([np.load(p)["imgs"] for p in parts])
    return imgs[:n] if n else imgs


def part_gpu(part):
    z = np.load(part)
    return str(z["gpu"]) if "gpu" in z.files else "unrecorded"  # parts written before the gpu field existed


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampler", choices=["ddim", "ddpm"], required=True)
    ap.add_argument("--steps", type=int, required=True, help="S, number of sampling steps")
    ap.add_argument("--eta", type=float, default=0.0, help="DDIM only")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spacing", default="quad", choices=["quad", "leading", "linspace", "trailing"],
                    help="quad = the paper's CIFAR-10 choice; S=1000 always uses all steps (leading)")
    ap.add_argument("--clip-sample", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--unet", default=None, help="EMA dir from src.train (default: pretrained model)")
    ap.add_argument("--quick", action="store_true", help="CPU smoke test: 4 images")
    args = ap.parse_args()
    if args.sampler == "ddpm" and args.eta:
        ap.error("--eta only applies to --sampler ddim")
    if args.quick:
        args.n, args.batch_size = 4, 4
    if args.spacing == "quad" and args.steps >= 1000:
        args.spacing = "leading"  # quad is degenerate when S = T

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.quick else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    unet = load_unet(device, args.unet)
    quad = quad_timesteps(args.steps) if args.spacing == "quad" else None
    sched = make_scheduler(args.sampler, "leading" if quad else args.spacing, args.clip_sample)
    if quad and args.sampler == "ddpm":
        # duplicates are no-op steps, but DDPMScheduler looks up "previous t" by value and would skip real steps
        sched.set_timesteps(timesteps=sorted(set(quad), reverse=True))
    else:
        sched.set_timesteps(args.steps)
    timesteps = quad[::-1] if quad and args.sampler == "ddim" else sched.timesteps.tolist()

    with torch.no_grad():  # warm-up so cuDNN autotuning is not timed
        unet(torch.zeros(args.batch_size, 3, 32, 32, device=device), 0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    n_chunks = math.ceil(args.n / args.batch_size)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    generated = 0
    for i in range(n_chunks):
        part = out / f"part_{i:05d}.npz"
        if part.exists():
            continue
        b = min(args.batch_size, args.n - i * args.batch_size)
        x, g = initial_noise(args.seed, i, b)
        _sync(device)
        t0 = time.perf_counter()
        if quad and args.sampler == "ddim":  # diffusers DDIMScheduler only does uniform skips
            x = ddim_sample(unet, x.to(device), sched.alphas_cumprod.to(device), quad, args.eta, g,
                            sched.config.clip_sample)
        else:
            x = run_sampler(unet, sched, x.to(device), args.eta, g)
        _sync(device)
        dt = time.perf_counter() - t0
        generated += b
        np.savez(part, imgs=to_uint8(x), time_s=dt, gpu=gpu)
        print(f"chunk {i + 1}/{n_chunks}: {b} imgs in {dt:.1f}s ({b / dt:.1f} img/s)", flush=True)

    if not generated and (out / "meta.json").exists():
        print("already complete, meta.json kept")  # rewriting would replace measured peak memory and device
        return
    parts = sorted(out.glob("part_*.npz"))
    n_done = sum(len(np.load(p)["imgs"]) for p in parts)
    total_s = sum(float(np.load(p)["time_s"]) for p in parts)  # measured per chunk, survives resumes
    meta = {
        **vars(args),
        "model": args.unet or MODEL_ID, "model_revision": None if args.unet else MODEL_REV,
        "scheduler": dict(sched.config), "timesteps": timesteps,
        "n_generated": n_done, "sample_time_s": round(total_s, 2),
        "imgs_per_s": round(n_done / total_s, 2),
        "device": " + ".join(sorted({part_gpu(p) for p in parts})),  # of the timed parts, not of this run
        "peak_mem_gb_last_run": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
        "torch": torch.__version__,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: meta[k] for k in ("n_generated", "sample_time_s", "imgs_per_s", "peak_mem_gb_last_run")}))


if __name__ == "__main__":
    main()
