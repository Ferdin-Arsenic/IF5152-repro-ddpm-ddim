# SPEC — Track G1: DDPM & DDIM reproduction on CIFAR-10

The grading rubric (from `reference/IF5152-Project-Assignment.md`) decides what matters:
Execution & rigor 30 · Root-cause analysis 30 · Ablation 20 · AI-tool audit 10 · Report 10.

---

## 1. Paper claims to target

> **Check every number below against the PDFs before it goes into the report.** They were written from memory, and a wrong number is exactly the kind of AI hallucination the audit section asks about. Save the PDFs in `reference/papers/` (gitignored) and cite table/page numbers.

**DDPM** (Ho et al., 2020, arXiv 2006.11239), Table 1, CIFAR-10 unconditional, L_simple:
FID **3.17**, IS **9.46 ± 0.11** (50k samples).
Setup: T = 1000, linear β from 1e-4 to 0.02, U-Net ~35.7M params, dropout 0.1, Adam lr 2e-4, batch 128, **800k steps**, EMA 0.9999, random horizontal flip, TPU v3-8.

**DDIM** (Song et al., 2021, arXiv 2010.02502), Table 1, CIFAR-10, same trained DDPM model, FID over 50k samples:

| S (steps) | 10 | 20 | 50 | 100 | 1000 |
|---|---|---|---|---|---|
| η = 0 (DDIM) | 13.36 | 6.84 | 4.67 | 4.16 | 4.04 |
| η = 1 | 41.07 | 18.36 | 8.01 | 5.78 | 4.73 |
| σ̂ (DDPM, larger variance) | 367.43 | 133.37 | 32.72 | 9.99 | 3.17 |

The DDIM table also has η = 0.2 and 0.5 rows; add them only if time allows.

---

## 2. Experiments

Run them in this order. Each one writes a CSV/JSON to `results/` and a log to `results/logs/`.

### E0 — Environment audit (Phase 1)
- `src/env_report.py`: GPU name, VRAM, driver, CUDA, torch / diffusers / torch-fidelity versions, Python, free disk. Output: `results/env_colab.json`.
- In Colab, `pip freeze` and pin the versions you actually used in `requirements.txt`.

### E1 — Main replication: pretrained DDPM + DDIM sampling (core of the grade)
- Model: `google/ddpm-cifar10-32` from HuggingFace (the official DDPM CIFAR-10 **non-EMA** checkpoint, ported; the papers' numbers need the EMA weights, built by `src/ema_weights.py`). Record the model revision hash.
- `src/sample.py`: generate N images for a given (sampler, S, η, seed, batch size). Save them as uint8 PNG files or one `.npz` to Drive. Log wall-clock time and images/sec (call `torch.cuda.synchronize()` before stopping the timer), plus peak memory.
- Grid: S ∈ {10, 20, 50, 100, 1000} × {η = 0, η = 1} at minimum. Add the σ̂ row if the scheduler supports it (`DDPMScheduler` with `variance_type="fixed_large"` at S = 1000 corresponds to the DDPM paper's 3.17).
- Sample count: 50k per cell is the target. First time S = 1000 on A100 with 1k images, extrapolate, and tell the user the cost before launching. If needed, use 50k for the key cells and 10k for the rest, and say so in the table.
- **Check the library's DDIM against a hand-written one:** write `src/ddim_manual.py`, a ~30-line DDIM update (x0-prediction → direction → x_{t-1}). For the same seed and S, it must match `diffusers.DDIMScheduler` output within tolerance. The user should be able to explain each line in the exam.
- Watch `DDIMScheduler` settings that the paper doesn't spell out but that change results: `timestep_spacing` ("leading" / "linspace" / "trailing"), `steps_offset`, `clip_sample`, `set_alpha_to_one`. The DDIM paper uses a **quadratic** skip for CIFAR-10 and linear for the other datasets (App. D.2). Write down what you chose and why. This feeds E5.

### E2 — FID / IS evaluation
- `src/fid.py`: wraps `torch-fidelity` (`calculate_metrics(input1=samples, input2='cifar10-train', fid=True, isc=True)`). The reference is the 50k CIFAR-10 **train** split, as in the papers.
- Output: `results/e1_fid_table.csv` with columns sampler, eta, S, n_samples, seed, fid, is_mean, is_std, sample_time_s, imgs_per_s, gpu.
- Plots (`results/plots/`): FID vs S (log x) per η, with the paper values as dashed lines; FID vs wall-clock sampling time.

### E3 — Mandatory ablation (assignment wording): FID and wall-clock time across 1000 → 100 → 50 → 20 steps, DDPM vs DDIM
- Mostly comes from E1/E2 data. Present it as a table plus the two plots above, and add a visual strip: the same seed, one image per S, DDPM vs DDIM.
- Extra diagnostic (cheap, strong for root-cause): interpolate in x_T between two seeds with DDIM η = 0 to show that the deterministic ODE gives a smooth latent space, which DDPM can't.

### E4 — FID estimator study (root-cause material)
- For one config (DDIM S = 50, η = 0): compute FID with n ∈ {1k, 5k, 10k, 50k}, and use 5 different seeds for n ≤ 10k. Report mean ± std. This shows the bias and noise of small-n FID, which the assignment lists as a friction point.
- Implementation sensitivity: the same 10k samples scored by (a) torch-fidelity's TF-ported Inception and (b) a torchvision-Inception FID (for example `torchmetrics` with its default feature extractor, or `clean-fid` in "clean" mode). Show that the numbers differ and explain why (weights, resize/interpolation, preprocessing).

### E5 — Training from scratch at reduced scale + budget analysis
- `src/train.py`: unconditional DDPM with **the paper config**. Build the model from the `UNet2DModel` config of `google/ddpm-cifar10-32` with random init, so the architecture is exactly the paper's. Settings: linear β, ε-prediction, MSE, Adam 2e-4 with warmup (DDPM used 5000 warmup steps; verify), grad clip 1.0, EMA 0.9999, horizontal flip, batch 128.
- Mixed precision (bf16 on A100) is allowed but must be listed as a deviation.
- Save a checkpoint to Drive every N steps and support `--resume`. Evaluate EMA FID with 10k samples (DDIM S = 100 for speed, stated in the table) at about 25k / 50k / 100k / … steps until the time budget runs out (aim for 100–200k steps).
- Outputs: `results/e5_train_curve.csv` (step, loss, fid10k, wall_clock_h) and a plot of FID vs training steps, with the pretrained model's FID as a horizontal line.
- **Budget extrapolation:** measured steps/sec on A100 (and T4 if you can get one briefly, otherwise say "not measured") → hours for 800k steps → number of Colab sessions needed. Record peak `torch.cuda.max_memory_allocated()` at batch 128 in fp32 and bf16, to show whether it fits in 16GB.

### E6 — Gap analysis vs the course script
Table in the report: paper config vs `reference/05_denoising_diffusion_model.py` defaults. The course script is class-conditional with CFG 0.15/2.0, uses a cosine schedule, base channels 48, EMA 0.999, and AdamW. For each row, say how the difference would affect the FID comparison. No run is required; one short run is optional.

---

## 3. Repo layout to build

```text
README.md            track, setup, exact reproduction commands per experiment, link to Drive for big files
requirements.txt     pinned from the Colab run
.gitignore
CLAUDE.md, SPEC.md
reference/           assignment + course materials (read-only)
src/
  env_report.py  sample.py  ddim_manual.py  fid.py  train.py  bench.py  plots.py
notebooks/
  00_env_and_smoke.ipynb      E0 + 1k-sample smoke test
  01_pretrained_and_scratch.ipynb  E1–E5 (merged former 01 + 02; one A100 session)
results/
  *.csv *.json  plots/  samples/ (small PNG grids only)  logs/
docs/
  learning-notes.md  ai-audit-log.md
report.md            (→ report.pdf at the end)
```

Notebooks only orchestrate: mount Drive, clone, `pip install -r requirements.txt`, call `python -m src.xxx ...`, copy small outputs back. Keep their outputs saved (the assignment requires it).
Every script uses `argparse`, a `--seed` flag, and a `--quick` flag that finishes on CPU in under a minute for local smoke tests.

---

## 4. Report (`report.md`, 4–6 pages), mapped to the assignment's section 4
1. **Paper claims:** the DDPM and DDIM tables above, with the papers' hardware and hyperparameters.
2. **Environment & gap analysis:** A100 vs paper TPU, versions, undocumented details (DDIM timestep spacing, clip_sample, FID implementation), and the E6 table.
3. **Results:** Paper vs Replicated (pretrained) vs Scratch-trained, side by side, with sample counts stated. Explain every gap of more than about 0.3 FID with evidence from E4/E5.
4. **Ablation:** E3 table, plots, and visual strip.
5. **AI audit:** tools used, 2–3 tasks they sped up, and ≥1 real bug drawn from `docs/ai-audit-log.md`.

---

## 5. Timeline (deadline Fri 11 Dec 2026 23:59 WIB)

| Date | Work |
|---|---|
| 3–4 Dec | Repo skeleton, E0, `sample.py` + `fid.py`, smoke test with 1k samples. Learn: forward process, L_simple. |
| 5–6 Dec | E1/E2 full grid, `ddim_manual.py` check. Start E5 training in the background. Learn: DDPM vs DDIM samplers. |
| 7–8 Dec | E4, E5 checkpoints + FID curve, E3 plots. Learn: FID. |
| 9 Dec | Budget extrapolation, E6 table, final plots. |
| 10–11 Dec | Report, AI audit, README commands, pin requirements, final check that the notebooks run top to bottom. Submit on Edunex (repo URL, track, notebook links). |

## 6. Definition of done
- [ ] Each table number traces back to a CSV in `results/` and a run log.
- [ ] README has copy-paste commands that regenerate each table and plot.
- [ ] Seeds and versions are pinned and recorded. Hardware is stated honestly (A100, plus what it means for T4).
- [ ] Ablation table and plots are in the report, plus the visual strip.
- [ ] `docs/ai-audit-log.md` has at least one real, documented bug.
- [ ] No checkpoints or datasets in git. The repo is private until after the deadline.
- [ ] The user can explain: forward closed form, L_simple, the DDPM step, the DDIM step (η = 0), why DDIM can skip steps, FID and its sample-size bias, and every gap in their table.
