"""Report figures from the committed CSVs in results/ (no GPU).

  python -m src.plots                                   # fig1-fig4 from results/*.csv
  python -m src.plots --samples <drive>/if5152_g1/samples   # also fig5, sample strip (Colab, CPU runtime is enough)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("results")
OUT = R / "plots"
# DDIM paper Table 1, CIFAR-10, 50k samples (checked against our EMA run; see report section 1)
PAPER = {
    "0.0": {10: 13.36, 20: 6.84, 50: 4.67, 100: 4.16, 1000: 4.04},
    "1.0": {10: 41.07, 20: 18.36, 50: 8.01, 100: 5.78, 1000: 4.73},
    "sigma_hat": {10: 367.43, 20: 133.37, 50: 32.72, 100: 9.99, 1000: 3.17},
}
# validated categorical slots 1-3 (dataviz reference palette); marker shape is the second encoding
SERIES = [("0.0", "DDIM η=0", "#257de0", "o"), ("1.0", "DDIM η=1", "#f47230", "s"),
          ("sigma_hat", "DDPM σ̂", "#00b894", "^")]
INK, INK2 = "#1f1f1f", "#6b6b6b"


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    ax.tick_params(colors=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")


def fid_vs_steps(ema):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for eta, name, c, m in SERIES:
        d = ema[ema.eta == eta].sort_values(["S", "n_samples"]).drop_duplicates("S", keep="last")
        ax.plot(d.S, d.fid, color=c, lw=2, marker=m, ms=8, mec="white", mew=1.5, label=f"{name} (ours)")
        p = PAPER[eta]
        ax.plot(list(p), list(p.values()), color=c, lw=1.2, ls="--", marker=m, ms=5, mfc="white", alpha=0.9,
                label=f"{name} (paper)")
    ax.set(xscale="log", yscale="log", xticks=[10, 20, 50, 100, 1000])
    ax.set_xticklabels(["10", "20", "50", "100", "1000"])
    style(ax, "Sampling steps S", "FID (log, lower is better)")
    ax.legend(frameon=False, fontsize=8, ncol=2, labelcolor=INK)
    ax.set_title("FID vs. steps (EMA model, 50k samples; S=1000 DDIM: 10k)", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_fid_vs_steps.png", dpi=200)


def fid_vs_time(ema, timing):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for eta, name, c, m in SERIES:
        d = ema[ema.eta == eta].sort_values(["S", "n_samples"]).drop_duplicates("S", keep="last")
        t = timing[timing.sampler == ("ddpm" if eta == "sigma_hat" else "ddim")].set_index("S").sample_time_s
        ax.plot(d.S.map(t), d.fid, color=c, lw=2, marker=m, ms=8, mec="white", mew=1.5, label=name)
        for s, x, y in zip(d.S, d.S.map(t), d.fid):
            if eta == "0.0":
                ax.annotate(f"S={s}", (x, y), textcoords="offset points", xytext=(6, -12), fontsize=7, color=INK2)
    ax.set(xscale="log", yscale="log")
    style(ax, "Seconds per 1000 images (A100, batch 1000)", "FID (log)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("Quality vs. wall-clock sampling cost", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_fid_vs_time.png", dpi=200)


def ema_vs_raw(ema, raw):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for df, name, c, m in [(raw, "Non-EMA weights (google/ddpm-cifar10-32)", "#f47230", "s"),
                           (ema, "EMA weights (ema_cifar10)", "#257de0", "o")]:
        d = df[(df.eta == "0.0") & (df.S < 1000)].sort_values("S")
        ax.plot(d.S, d.fid, color=c, lw=2, marker=m, ms=8, mec="white", mew=1.5, label=name)
    p = PAPER["0.0"]
    ax.plot([s for s in p if s < 1000], [v for s, v in p.items() if s < 1000], color=INK2, lw=1.2, ls="--",
            label="Paper (DDIM Table 1)")
    ax.set(xscale="log", xticks=[10, 20, 50, 100])
    ax.set_xticklabels(["10", "20", "50", "100"])
    style(ax, "Sampling steps S (DDIM η=0, 50k samples)", "FID")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("Same architecture, EMA vs. raw weights", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_ema_vs_raw.png", dpi=200)


def training(log, e5, ref_fid):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))  # two measures -> two panels, no dual axis
    smooth = log.loss.rolling(20, min_periods=1).mean()
    a.plot(log.step / 1e3, smooth, color="#257de0", lw=2)
    a.set_yscale("log")
    style(a, "Training step (×1000)", "L_simple (rolling mean, log)")
    a.set_title("Training loss", color=INK, fontsize=10)
    steps = [int(m) for m in e5.model.str.extract(r"step(\d+)")[0]]
    b.plot([s / 1e3 for s in steps], e5.fid, color="#257de0", lw=2, marker="o", ms=8, mec="white", mew=1.5,
           label="Ours, from scratch (EMA, 10k samples)")
    for s, f in zip(steps, e5.fid):
        b.annotate(f"{f:.1f}", (s / 1e3, f), textcoords="offset points", xytext=(0, 8), ha="center",
                   fontsize=7, color=INK)
    b.axhline(ref_fid, color=INK2, lw=1.2, ls="--", label=f"Official EMA, 800k steps (50k samples): {ref_fid:.2f}")
    b.set_yscale("log")
    style(b, "Training step (×1000)", "FID, DDIM η=0 S=100 (log)")
    b.legend(frameon=False, fontsize=7, labelcolor=INK)
    b.set_title("FID during training", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_training.png", dpi=200)


def sample_strip(samples_dir, k=6):
    """Same x_T (seed 0, chunk 0) for every sampler and S, so image i is comparable across all cells."""
    cols = [("ddim_S{}_eta0", "DDIM η=0"), ("ddim_S{}_eta1", "DDIM η=1"), ("ddpm_S{}", "DDPM σ̂")]
    steps = (10, 20, 50, 100, 1000)
    fig, axes = plt.subplots(len(steps), len(cols), figsize=(9, 4.2))
    for r, S in enumerate(steps):
        for c, (tag, label) in enumerate(cols):
            ax = axes[r, c]
            part = sorted(Path(samples_dir).glob(f"ema_{tag.format(S)}_seed0_n*/part_00000.npz"))[0]
            ax.imshow(np.concatenate(list(np.load(part)["imgs"][:k]), axis=1), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(label, color=INK, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"S={S}", rotation=0, ha="right", va="center", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_samples.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", help="Drive samples/ dir; adds fig5 sample strip (needs part_00000.npz files)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    read = lambda f: pd.read_csv(R / f, dtype={"eta": str})
    ema, raw, e5 = read("e1_fid_table_ema.csv"), read("e1_fid_table.csv"), read("e5_fid.csv")
    timing = pd.read_csv(R / "e3_timing.csv")
    log = pd.read_csv(R / "logs/e5_train_log.csv")
    assert len(ema) and len(e5) == 4, "unexpected results files"
    fid_vs_steps(ema)
    fid_vs_time(ema, timing)
    ema_vs_raw(ema, raw)
    ref = ema[(ema.eta == "0.0") & (ema.S == 100)].fid.item()
    training(log, e5, ref)
    if args.samples:
        sample_strip(args.samples)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
