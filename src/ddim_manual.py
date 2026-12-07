"""E1: hand-written DDIM sampler (Song et al. 2021, Eq. 12), checked against diffusers.DDIMScheduler.

  python -m src.ddim_manual --quick                # CPU, 2 images, S=10
  python -m src.ddim_manual --steps 50 --n 16      # GPU check with the real model
"""
import argparse
import json

import torch


@torch.no_grad()
def ddim_sample(unet, x, alphas_cumprod, seq, eta=0.0, generator=None, clip=False):
    """seq: ascending sub-sequence of timesteps (the paper's tau), any spacing."""
    ts = list(seq)[::-1]
    for i, t in enumerate(ts):
        a_t = alphas_cumprod[t]
        a_prev = alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0)  # last step lands on x_0: alpha_bar = 1
        eps = unet(x, t).sample                                        # epsilon_theta(x_t, t)
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()                 # predicted x_0
        if clip:
            x0 = x0.clamp(-1, 1)
        sigma = eta * ((1 - a_prev) / (1 - a_t)).sqrt() * (1 - a_t / a_prev).sqrt()
        direction = (1 - a_prev - sigma ** 2).sqrt() * eps             # "direction pointing to x_t"
        x = a_prev.sqrt() * x0 + direction
        if eta > 0:
            # same draw order and device as diffusers' randn_tensor with a CPU generator
            x = x + sigma * torch.randn(x.shape, generator=generator).to(x.device)
    return x


def main():
    from src.sample import initial_noise, load_unet, make_scheduler, run_sampler  # src.sample imports ddim_sample

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-3, help="max |diff| allowed, images in [-1, 1]")
    ap.add_argument("--out", default=None, help="optional JSON path for the result")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.steps, args.n = 10, 2

    device = torch.device("cuda" if torch.cuda.is_available() and not args.quick else "cpu")
    unet = load_unet(device)
    sched = make_scheduler("ddim")  # leading spacing, no clipping, alpha_bar_prev = 1 at the last step
    sched.set_timesteps(args.steps)
    result = {"steps": args.steps, "n": args.n, "seed": args.seed, "device": str(device)}
    for eta in (0.0, 1.0):
        x_T, g1 = initial_noise(args.seed, 0, args.n)
        _, g2 = initial_noise(args.seed, 0, args.n)  # fresh generator in the same state for the second run
        lib = run_sampler(unet, sched, x_T.to(device), eta, g1)
        man = ddim_sample(unet, x_T.to(device), sched.alphas_cumprod.to(device), range(0, 1000, 1000 // args.steps), eta, g2)
        diff = (lib - man).abs().max().item()
        result[f"max_abs_diff_eta{eta:g}"] = diff
        print(f"eta={eta:g}: max |diffusers - manual| = {diff:.2e}")
        assert diff < args.tol, f"manual DDIM differs from diffusers at eta={eta}: {diff}"
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    print("OK: manual DDIM matches diffusers.DDIMScheduler")


if __name__ == "__main__":
    main()
