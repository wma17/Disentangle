# DC-VAE experiments — monitored summary

Updated after code changes and monitored runs on March 24, 2026 under `conda activate maw6`.

## Environment

- Conda env: `maw6`
- Command prefix: `cd /home/maw6/maw6/Disentangle && conda activate maw6 && PYTHONPATH=.`
- Device: CUDA
- GPU: `NVIDIA GeForce RTX 4090`
- Data root: `/home/maw6/maw6/unc_regression/data`

## What changed in this pass

- Added frozen-latent evaluation and probes:
  - `evaluate.py`
  - `dc_vae/evaluation/probes.py`
  - `dc_vae/evaluation/metrics.py`
- Added ERM baseline runner:
  - `run_baselines.py`
  - `baselines/standard_cnn.py`
- Added swap-stage training support:
  - `dc_vae/losses/swap.py`
  - scheduled swap losses in `dc_vae/losses/combined.py`
- Added a `z_c=0` class-ambiguity regularizer for Tier 1 experiments.
- Replaced Tier-2 “gray noise” sample panels with retrieval-based real-image visualization in `dc_vae/evaluation/visualizations.py`.
- Pruned quick smoke runs, intermediate checkpoints, and large stacks of redundant sample images. Only essential final artifacts were kept.

## 1. Colored MNIST

### A. Old 0.95 benchmark recap

The original concern from the previous pass was correct:

| Setting | ERM biased acc | ERM unbiased acc | Gap |
|---|---:|---:|---:|
| `bias_ratio_train=0.95` | 0.9963 | 0.9637 | 0.0326 |

Interpretation:

- The `0.95` protocol was too weak.
- ERM stayed strong on the “unbiased” split.
- That benchmark did not create the intended shortcut-learning failure mode.

### B. Stronger 0.99 benchmark

I reran the ERM baseline with `bias_ratio_train=0.99`.

- Config: `configs/colored_mnist_bias99_baseline.yaml`
- Checkpoint: `runs/baseline_colored_mnist_erm_bias99/final.pt`
- Log: `runs/colored_mnist_bias99_baseline_30ep.log`

| Metric | Value |
|---|---:|
| Biased test accuracy | 0.9975 |
| Unbiased test accuracy | 0.8412 |
| Bias gap | 0.1563 |

Interpretation:

- This is a much better synthetic bias benchmark.
- ERM now shows the failure mode we actually want to beat.
- The shift from `0.95` to `0.99` is worth keeping.

### C. Existing DC-VAE results on 0.95

These are still useful as diagnostics of the latent split:

| Model | Biased acc | Unbiased acc | Gap |
|---|---:|---:|---:|
| Original DC-VAE | 0.9834 | 0.9021 | 0.0813 |
| Tuned DC-VAE | 0.9687 | 0.8749 | 0.0938 |

Probe takeaway on the original run:

- `z_c -> confounder` on unbiased test: `0.2340`
- `z_s -> class` on unbiased test: `0.7802`

So the latent split is still failing:

- `z_c` still carries color above chance.
- `z_s` still carries too much class information.
- This matches the visual observation that `recon z_c=0` is nearly identical to the input on Colored MNIST.

### D. Swap-stage implementation and outcome

I implemented the swap idea in code:

- Counterfactual decode: `z_c^A + z_s^B`
- Re-encode consistency for the mixed sample
- Swapped-sample classification on recovered `z_c`
- A Tier-1 `z_c=0` class-ambiguity regularizer in the latest variant

Configs added:

- `configs/colored_mnist_bias99_swap.yaml`
- `configs/colored_mnist_bias99_swap_v2.yaml`
- `configs/colored_mnist_bias99_swap_v3.yaml`

Result:

- All three swap variants were monitored and stopped early because they were clearly going in the wrong direction.
- They fit the biased split extremely well, but unbiased accuracy collapsed badly once the swap losses turned on.

Observed ranges before stopping:

| Variant | Last epoch kept | Biased acc | Unbiased acc |
|---|---:|---:|---:|
| Swap v1 (`swap_c + swap_s + swap_cls`) | 18 | 0.9903 | 0.3574 |
| Swap v2 (`swap_c + swap_cls`, no `swap_s`) | 18 | 0.9848 | 0.2726 |
| Swap v3 (`swap_c + swap_cls + zero-cls`) | 16 | 0.9824 | 0.2685 |

Interpretation:

- The swap mechanism is implemented, but the current loss formulation does **not** solve the problem.
- In practice it is pushing the model to overfit the biased split and making OOD accuracy much worse than the `0.99` ERM baseline.
- So the idea is feasible to implement, but the current version is not yet the right objective.

### Colored MNIST conclusion

Current state:

1. The benchmark issue is partly fixed by moving from `0.95` to `0.99`.
2. The current DC-VAE latent split still has the same core failure:
   - `z_s` retains too much class information.
   - `z_c=0` reconstructions remain too informative.
3. The first three swap/cycle training variants did not help and were worse than ERM on the stronger benchmark.

## 2. Waterbirds

The model metrics themselves are unchanged from the previous pass:

- Config: `configs/waterbirds.yaml`
- Checkpoint: `runs/dc_vae_waterbirds/final.pt`
- Eval report: `runs/dc_vae_waterbirds/eval_report.json`
- Log: `runs/waterbirds_30ep.log`

| Metric | Value |
|---|---:|
| Val accuracy | 0.7515 |
| Val worst-group accuracy | 0.3308 |
| Test accuracy | 0.7570 |
| Test worst-group accuracy | 0.2928 |

What changed here is the visualization:

- Old panel: feature-error maps that looked like gray noise.
- New panel: retrieval-based real-image view saved at
  - `runs/dc_vae_waterbirds/samples/final_retrieval_panel.png`

Interpretation of the new panel:

- It now shows actual bird images instead of pseudo-image noise.
- The retrieved images for both “full decode” and `z_c=0` are still very close to the originals.
- That suggests `z_c` is still contributing little in the Tier-2 feature reconstruction path, consistent with the leakage seen in the probes.

## 3. Main findings

1. The stronger `ColoredMNIST` bias setting (`0.99`) is a better benchmark and should replace `0.95` for the core comparison.
2. The Waterbirds visualization problem is fixed: the project now produces interpretable real-image retrieval panels instead of misleading gray-noise plots.
3. The swap/counterfactual stage is implemented, but the first versions did not improve disentanglement or robustness.
4. The current bottleneck remains the same:
   - `z_s` is too expressive and still carries class information.
   - `z_c` is not yet the unique carrier of class content.

## 4. Recommended next actions

1. Keep using `bias_ratio_train=0.99` for Colored MNIST.
2. Do **not** keep iterating on the current swap loss exactly as-is; it is not helping.
3. The next meaningful fix is likely one of:
   - explicit confounder supervision on `z_s`
   - explicit confounder removal from `z_c`
   - a stronger architectural separation between content and style paths
4. After that, rerun the `0.99` baseline comparison and inspect whether `recon z_c=0` finally degrades visibly.

## 5. Essential artifact paths

- ERM baseline on `0.99` bias:
  - `runs/colored_mnist_bias99_baseline_30ep.log`
  - `runs/baseline_colored_mnist_erm_bias99/final.pt`
- Original DC-VAE eval:
  - `runs/dc_vae_colored_mnist/eval_report.json`
- Tuned DC-VAE eval:
  - `runs/dc_vae_colored_mnist_tuned/eval_report.json`
- Waterbirds eval:
  - `runs/dc_vae_waterbirds/eval_report.json`
- Waterbirds realistic retrieval panel:
  - `runs/dc_vae_waterbirds/samples/final_retrieval_panel.png`
