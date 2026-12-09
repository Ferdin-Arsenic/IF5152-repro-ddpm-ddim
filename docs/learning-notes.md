# Learning notes (G1: DDPM & DDIM)

Running notes and likely UAS questions. Updated as each piece is built.
Equation references point to `reference/05_diffusion_probabilistic_models.md` (§ numbers).

## 1. Forward process (§2.1–2.2)
- Noise is added step by step: q(x_t | x_{t-1}) = N(√(1-β_t) x_{t-1}, β_t I), with β linear from 1e-4 to 0.02, T = 1000.
- **Closed form:** with α_t = 1-β_t and ᾱ_t = ∏ α_s,
  **x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε**, ε ~ N(0, I).
  You can jump to any t in one step, so training picks a random t per image (no loop over t).
- ᾱ_1000 ≈ 4e-5, so x_T is almost pure noise.

## 2. Training objective L_simple (§2.4)
- The network ε_θ(x_t, t) predicts the noise that was added. Loss: **‖ε − ε_θ(x_t, t)‖²**, t ~ Uniform{1..T}.
- Why noise and not the image: the posterior mean μ̃_t can be written in terms of ε, and Ho et al. found that dropping the VLB weights (L_simple) gives better FID (3.17).
- In code: `src/train.py`, the 3 lines after `# forward closed form` and `# L_simple`. A random model gives loss ≈ 1.0 at step 1, because predicting ε ≈ 0 gives MSE ≈ Var(ε) = 1 (checked in the CPU smoke test).
- EMA: hand-written with constant decay 0.9999 (`e.lerp_(p, 1 - decay)`). diffusers `EMAModel` adds a built-in warm-up `(1+step)/(10+step)` that the DDPM paper does not use.
- **Why sample with EMA weights:** θ_ema ← 0.9999·θ_ema + 0.0001·θ is a running average over roughly the last 10k steps. It cancels the step-to-step noise of the last optimizer updates. Same architecture, same training run, only different weights.
- **Measured here** (DDIM η = 0, S = 10, 50k samples, seed 0): non-EMA FID 22.80, EMA FID 13.53, paper 13.36. `google/ddpm-cifar10-32` turned out to be the non-EMA copy (`src/ema_weights.py`).

## 3. DDPM sampler, ancestral (§4.1)
- x_{t-1} = 1/√α_t · (x_t − β_t/√(1−ᾱ_t) · ε_θ) + σ_t z.
- Two choices for σ_t²: β̃_t (posterior, "fixed_small") or β_t ("fixed_large"). The pretrained `google/ddpm-cifar10-32` config uses **fixed_large**. This is the σ̂ row in the DDIM table (FID 3.17 at S = 1000).
- With S < 1000 steps, the "β" becomes 1 − ᾱ_t/ᾱ_prev for the skipped jump. The noise is then too large, so DDPM gets bad FID at small S (367 at S = 10).
- In code: `make_scheduler("ddpm")` in `src/sample.py` (diffusers `DDPMScheduler`, clip x̂_0 to [−1, 1] like the original code).

## 4. DDIM sampler (§4.2), the core of this project
Per step, from t to the previous kept step t' (ᾱ_t' = 1 at the end):
1. x̂_0 = (x_t − √(1−ᾱ_t) ε_θ) / √ᾱ_t: predict the clean image.
2. σ_t = η · √((1−ᾱ_t')/(1−ᾱ_t)) · √(1 − ᾱ_t/ᾱ_t')
3. x_t' = √ᾱ_t' · x̂_0 + √(1−ᾱ_t'−σ_t²) · ε_θ + σ_t z

- η = 0: σ = 0, fully deterministic (the same x_T always gives the same image). η = 1: same noise level as the DDPM posterior.
- **Why DDIM can skip steps:** DDIM only keeps the *marginals* q(x_t | x_0) of DDPM, not the Markov chain. Training only used those marginals (L_simple samples t directly from the closed form), so the same ε_θ works on any subsequence τ of timesteps, with no retraining.
- Hand-written version: `ddim_sample` in `src/ddim_manual.py`. Checked against `diffusers.DDIMScheduler`. CPU, S = 10, 2 images: max |diff| = 0 (η = 0) and 8.5e-7 (η = 1).

### Settings the paper does not spell out (feeds the gap analysis)
| Setting | Chosen | Why |
|---|---|---|
| `timestep_spacing` | `quad`: t = int(linspace(0, √(0.8T), S)²), up to ≈800; `leading` (all steps) at S = 1000 | DDIM paper App. D.2: quadratic for CIFAR-10, linear for the rest. Formula from `ermongroup/ddim`. Denser steps near t = 0, where image detail is decided. `leading` is still available for comparison. |
| `steps_offset` | 0 | Same as above. |
| `set_alpha_to_one` | True | The last step goes to ᾱ = 1, i.e. returns x̂_0. |
| `clip_sample` | DDIM: False, DDPM: True | Verified in `ermongroup/ddim` `functions/denoising.py`: `generalized_steps` does not clamp x̂_0, `ddpm_steps` does. |

## Likely exam questions (short answers)
- *Your first FID table was far from the paper. Why, and how did you prove it?* The HF checkpoint holds non-EMA weights: all 328 tensors equal the official `cifar10` file, none equal `ema_cifar10`. Rebuilding the EMA model moved FID at S = 10 from 22.80 to 13.53 (paper 13.36).
- *Why can we train without simulating the chain?* Closed form x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε.
- *What does the network predict?* The noise ε (not x_0, not the mean). The loss is MSE between ε and ε_θ.
- *Why does DDIM need no retraining?* Same marginals q(x_t|x_0), and L_simple only depends on those.
- *What does η control?* The amount of fresh noise per step. 0 = deterministic ODE-like, 1 = DDPM-like.
- *Why is DDPM bad at S = 10?* The variance of each big jump (1 − ᾱ_t/ᾱ_t') is large and the model's mean is not accurate enough over big jumps. The added noise is not removed.
- *What is "leading" vs "trailing" spacing?* Where the subsequence of timesteps starts. It changes FID at small S, and the paper doesn't name it. That is an undocumented hyperparameter.
