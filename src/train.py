"""E5: train the paper's DDPM (CIFAR-10, unconditional, L_simple) from random init, resumable.

Writes to --ckpt-dir: last.pt (resume state, overwritten atomically) and ema_stepXXXXXXX/ (EMA weights
loadable by `python -m src.sample --unet <dir>`), plus a CSV log (--log).

  python -m src.train --ckpt-dir /content/drive/.../e5 --max-steps 150000 --bf16
"""
import argparse
import copy
import csv
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from diffusers import DDPMScheduler, UNet2DModel

from src.sample import MODEL_ID, MODEL_REV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--log", default="results/logs/e5_train_log.csv")
    ap.add_argument("--data", default="/content/data")
    ap.add_argument("--max-steps", type=int, default=150_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=5000)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--bf16", action="store_true", help="autocast bf16 (deviation from the fp32 paper run)")
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--ema-snapshots", default="25000,50000,100000,150000,200000")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="CPU smoke test on FakeData: 3 steps, batch 4")
    args = ap.parse_args()
    if args.quick:
        args.max_steps, args.batch_size, args.log_every, args.ckpt_every = 3, 4, 1, 2
        args.ema_snapshots = "3"
    snapshots = {int(s) for s in args.ema_snapshots.split(",")}

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.quick else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Paper architecture: the pretrained model's config, random init, dropout 0.1 (the config omits it)
    unet = UNet2DModel.from_config(UNet2DModel.load_config(MODEL_ID, revision=MODEL_REV), dropout=0.1).to(device)
    ema = copy.deepcopy(unet).eval().requires_grad_(False)
    sched = DDPMScheduler.from_pretrained(MODEL_ID, revision=MODEL_REV)  # linear betas, T=1000
    abar = sched.alphas_cumprod.to(device)
    opt = torch.optim.Adam(unet.parameters(), lr=args.lr)
    warm = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))

    step, wall_s = 0, 0.0
    last = ckpt_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)  # set_rng_state needs a CPU tensor
        unet.load_state_dict(ck["unet"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); warm.load_state_dict(ck["warm"])
        step, wall_s = ck["step"], ck["wall_s"]
        torch.set_rng_state(ck["rng"])
        print(f"resumed from step {step}")

    tf = T.Compose([T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])  # [-1, 1]
    ds = (torchvision.datasets.FakeData(64, (3, 32, 32), transform=tf) if args.quick
          else torchvision.datasets.CIFAR10(args.data, train=True, download=True, transform=tf))
    # shortcut: data order and CUDA RNG are not restored on resume; negligible for FID
    dl = torch.utils.data.DataLoader(ds, args.batch_size, shuffle=True, drop_last=True,
                                     num_workers=0 if args.quick else 4, pin_memory=device.type == "cuda")

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    new_log = not Path(args.log).exists()
    log_f = open(args.log, "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["step", "loss", "lr", "steps_per_s", "wall_clock_h", "peak_mem_gb", "bf16", "batch_size", "gpu"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    unet.train()
    loss_sum, n_loss, t_log = 0.0, 0, time.perf_counter()
    while step < args.max_steps:
        for x0, _ in dl:
            x0 = x0.to(device, non_blocking=True)
            t = torch.randint(0, len(abar), (x0.shape[0],), device=device)
            eps = torch.randn_like(x0)
            a = abar[t].view(-1, 1, 1, 1)
            x_t = a.sqrt() * x0 + (1 - a).sqrt() * eps                     # forward closed form
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                loss = F.mse_loss(unet(x_t, t).sample.float(), eps)       # L_simple
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step(); warm.step()
            with torch.no_grad():  # plain EMA with constant decay, as in the DDPM code (no EMA warm-up)
                for e, p in zip(ema.parameters(), unet.parameters()):
                    e.lerp_(p, 1 - args.ema_decay)
            step += 1
            loss_sum += loss.item(); n_loss += 1

            if step % args.log_every == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t_log
                wall_s += dt
                peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
                log.writerow([step, round(loss_sum / n_loss, 5), warm.get_last_lr()[0], round(n_loss / dt, 2),
                              round(wall_s / 3600, 4), peak and round(peak, 2), args.bf16, args.batch_size, gpu])
                log_f.flush()
                print(f"step {step} loss {loss_sum / n_loss:.4f} {n_loss / dt:.2f} it/s", flush=True)
                loss_sum, n_loss, t_log = 0.0, 0, time.perf_counter()
            if step in snapshots:
                ema.save_pretrained(ckpt_dir / f"ema_step{step:07d}")
            if step % args.ckpt_every == 0 or step == args.max_steps:
                tmp = ckpt_dir / "last.pt.tmp"
                torch.save({"unet": unet.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                            "warm": warm.state_dict(), "step": step, "wall_s": wall_s,
                            "rng": torch.get_rng_state(), "args": vars(args)}, tmp)
                os.replace(tmp, last)  # atomic: a session drop mid-save never corrupts last.pt
            if step >= args.max_steps:
                break
    log_f.close()
    print(f"done at step {step}")


if __name__ == "__main__":
    main()
