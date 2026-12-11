# IF5152 Reproducibility Project — Track G1: DDPM & DDIM on CIFAR-10

Replicates DDPM (Ho et al., NeurIPS 2020) FID/IS and the DDIM steps-vs-FID trade-off (Song et al., ICLR 2021)
with the official DDPM CIFAR-10 EMA weights (built by `src/ema_weights.py`; `google/ddpm-cifar10-32`, HF revision `267b167`, is the non-EMA copy and serves as the ablation), plus a reduced-scale
from-scratch training run. Full plan: [SPEC.md](SPEC.md).

## Main results
Full write-up (Indonesian, IEEE format, 6 pages): [report.pdf](report.pdf).

| Claim | Paper | This repo |
|---|---|---|
| DDPM, T=1000, 50k samples (FID / IS) | 3.17 / 9.46 ± 0.11 | **3.18 / 9.49 ± 0.13** |
| DDIM η=0, S=10 / 20 / 50 / 100 (FID, 50k) | 13.36 / 6.84 / 4.67 / 4.16 | 13.53 / 6.97 / 4.72 / 4.21 |
| Non-EMA HF checkpoint, DDIM η=0, S=10 (FID, 50k) | n/a | 22.80 (root cause: the HF checkpoint is non-EMA) |
| From scratch, 150k steps (19% of 800k), FID at 10k samples | n/a | 8.26 |

Not reproduced: the full 800k-step training (about 23-32 h on an A100) and DDPM σ̂ at S=10/20/100, where the gap to the paper is unexplained (report Section III-A).

## Setup
Real runs: Google Colab. The main runs (EMA grid, timing, training) used an A100; the smoke test and some non-EMA cells used an L4. The GPU name is recorded in every result row. Open a notebook from `notebooks/` and add a Colab secret `GH_TOKEN`
(a GitHub token with access to this private repo). The notebooks clone the repo into Google Drive (`MyDrive/if5152_g1/repo_<nb>`, symlinked to `/content/repo`),
so `results/` survives a runtime drop. Samples and checkpoints also go to `MyDrive/if5152_g1/`. After a disconnect,
reconnect and re-run the same cell: finished work is skipped and training resumes from `last.pt`. Part E of notebook 01 (the sample strip) is separate: run only that cell, on a CPU runtime. Only small files in `results/` are committed.

Local CPU smoke tests (no GPU needed):
```bash
python -m venv .venv && .venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m src.ddim_manual --quick                     # manual DDIM == diffusers DDIMScheduler
.venv/Scripts/python -m src.sample --quick --sampler ddim --steps 10 --eta 1 --out tmp/s
.venv/Scripts/python -m src.fid --quick --samples tmp/s --csv tmp/fid.csv   # FID(x, x) = 0
.venv/Scripts/python -m src.train --quick --ckpt-dir tmp/e5 --log tmp/e5.csv
```

## Reproduction commands
| Exp | What | Notebook | Command (core) | Output |
|---|---|---|---|---|
| E0 | environment | `00_env_and_smoke` | `python -m src.env_report --out results/env_colab.json` | `results/env_colab.json` |
| E1 | manual DDIM check | `00_env_and_smoke` | `python -m src.ddim_manual --steps 50 --n 16 --out results/ddim_manual_check.json` | `results/ddim_manual_check.json` |
| E1 | samples per (sampler, S, η) | `01_pretrained_and_scratch` | `python -m src.sample --sampler ddim --steps 50 --eta 0 --n 50000 --batch-size 1000 --seed 0 --out <drive dir>` | Drive `samples/<cell>/` |
| E2 | FID/IS vs CIFAR-10 train | `01_pretrained_and_scratch` | `python -m src.fid --samples <drive dir> --csv results/e1_fid_table.csv` | `results/e1_fid_table.csv` |
| E1 | EMA weights (official `ema_cifar10`) | `01_pretrained_and_scratch` | `python -m src.ema_weights --out <drive>/ema_cifar10`, then the same sample/FID commands with `--csv results/e1_fid_table_ema.csv` | `results/e1_fid_table_ema.csv` |
| E3 | sampling time | `01_pretrained_and_scratch` | no standalone script; written by the Part C cell | `results/e3_timing.csv` |
| E5 | train from scratch | `01_pretrained_and_scratch` | `python -m src.train --ckpt-dir <drive>/e5 --max-steps 150000 --bf16` | `results/logs/e5_train_log.csv`, `results/e5_fid.csv` |

`--sampler ddpm` is the DDPM ancestral sampler with σ² = β (`fixed_large`, the "σ̂" row of DDIM Table 1).
Sampling and training both resume where they stopped if a command is re-run with the same arguments.

Report figures (local, CPU, from the committed CSVs): `python -m src.plots` → `results/plots/fig1–fig4`.
Sample strip (needs the Drive samples; a Colab CPU runtime is enough): `python -m src.plots --samples <drive>/if5152_g1/samples` → `fig5_samples.png`.
Report: [report.pdf](report.pdf), with the same text as [report.md](report.md) and `report.docx`. The gap table (E6) is in report Section II.

Not built: full E4 FID-estimator study (only two n-pairs, 1k-vs-50k and 10k-vs-50k, see report Section IV-C).

## Repo
`src/` scripts · `notebooks/` Colab orchestration · `results/` CSV/JSON/plots/logs ·
`docs/learning-notes.md` · `docs/ai-audit-log.md` · `reference/` course material (read-only).
