# DC-VAE experiments — monitored summary

Updated after running and monitoring experiments under `conda activate maw6` on March 24, 2026.

## Environment

- Conda env: `maw6`
- Command prefix: `cd /home/maw6/maw6/Disentangle && conda activate maw6 && PYTHONPATH=.`
- Device: CUDA
- GPU: `NVIDIA GeForce RTX 4090`
- Data root: `/home/maw6/maw6/unc_regression/data`

## What was added in this pass

- Checkpoint evaluation script: `evaluate.py`
- Frozen-latent probe utilities: `dc_vae/evaluation/probes.py`
- Reusable evaluation metrics: `dc_vae/evaluation/metrics.py`
- ERM baseline runner: `run_baselines.py`
- Baseline model definitions: `baselines/standard_cnn.py`
- Configs:
  - `configs/colored_mnist_baseline.yaml`
  - `configs/colored_mnist_tuned.yaml`

## 1. Colored MNIST

### A. Original DC-VAE run (50 epochs)

- Config: `configs/colored_mnist.yaml`
- Checkpoint: `runs/dc_vae_colored_mnist/final.pt`
- Eval report: `runs/dc_vae_colored_mnist/eval_report.json`
- Training log: `runs/colored_mnist_50ep.log`

| Metric | Value |
|---|---:|
| Biased test accuracy | 0.9834 |
| Unbiased test accuracy | 0.9021 |
| Bias gap | 0.0813 |
| Unbiased adversary accuracy | 0.9019 |

Unbiased probe results:

| Probe | Value |
|---|---:|
| `z_c -> class` | 0.9174 |
| `z_c -> confounder` | 0.2340 |
| `z_s -> class` | 0.7802 |
| `z_s -> confounder` | 0.7370 |

Interpretation:

- Classification is decent, but the disentanglement target is not met.
- `z_c` still contains color information above chance.
- `z_s` still contains a large amount of class information.
- This fails the plan’s success criteria for Experiment 1.

### B. ERM baseline (30 epochs)

- Config: `configs/colored_mnist_baseline.yaml`
- Checkpoint: `runs/baseline_colored_mnist_erm/final.pt`
- Training log: `runs/colored_mnist_baseline_30ep.log`

| Metric | Value |
|---|---:|
| Biased test accuracy | 0.9963 |
| Unbiased test accuracy | 0.9637 |
| Bias gap | 0.0326 |

Interpretation:

- This is the most important result from this pass.
- The plain ERM CNN is already very strong on the unbiased split.
- That directly contradicts the roadmap assumption that the baseline should collapse to roughly `30%–60%` on unbiased Colored MNIST.
- On the current implementation of `ColoredMNIST`, the benchmark is **not creating the intended failure mode**.

### C. Tuned DC-VAE run (60 epochs)

- Config: `configs/colored_mnist_tuned.yaml`
- Changes vs original:
  - `beta_c: 2.0`
  - `gamma: 2.0`
  - `lambda_adv: 2.0`
  - `p_drop_zc: 0.5`
  - `p_drop_zc_finetune: 0.2`
  - `adversary_hidden: 128`
  - `lr_adv: 0.0005`
- Checkpoint: `runs/dc_vae_colored_mnist_tuned/final.pt`
- Eval report: `runs/dc_vae_colored_mnist_tuned/eval_report.json`
- Training log: `runs/colored_mnist_tuned_60ep.log`

| Metric | Value |
|---|---:|
| Biased test accuracy | 0.9687 |
| Unbiased test accuracy | 0.8749 |
| Bias gap | 0.0938 |
| Unbiased adversary accuracy | 0.9426 |

Unbiased probe results:

| Probe | Value |
|---|---:|
| `z_c -> class` | 0.9235 |
| `z_c -> confounder` | 0.2231 |
| `z_s -> class` | 0.7791 |
| `z_s -> confounder` | 0.7576 |

Interpretation:

- Stronger adversarial pressure and stronger `z_c` dropout did **not** fix the leakage problem.
- `z_c -> confounder` improved only slightly (`0.2340 -> 0.2231`).
- `z_s -> class` stayed very high.
- Accuracy got worse than the original DC-VAE and much worse than the ERM baseline.

### Colored MNIST conclusion

Current ranking on the implemented benchmark:

| Model | Biased acc | Unbiased acc | Gap |
|---|---:|---:|---:|
| ERM baseline | **0.9963** | **0.9637** | **0.0326** |
| Original DC-VAE | 0.9834 | 0.9021 | 0.0813 |
| Tuned DC-VAE | 0.9687 | 0.8749 | 0.0938 |

Takeaway:

- The current `ColoredMNIST` implementation is not supporting the intended claim.
- ERM is stronger than both DC-VAE variants.
- Further DC-VAE hyperparameter tuning on this exact benchmark is unlikely to be the right next step.
- The next useful step is to **fix or strengthen the synthetic bias protocol** before spending more time on ablations.

## 2. Waterbirds

- Config: `configs/waterbirds.yaml`
- Checkpoint: `runs/dc_vae_waterbirds/final.pt`
- Eval report: `runs/dc_vae_waterbirds/eval_report.json`
- Training log: `runs/waterbirds_30ep.log`

| Metric | Value |
|---|---:|
| Val accuracy | 0.7515 |
| Val worst-group accuracy | 0.3308 |
| Test accuracy | 0.7570 |
| Test worst-group accuracy | 0.2928 |
| Test adversary accuracy | 0.7649 |

Probe results:

| Split | `z_c -> class` | `z_c -> confounder` | `z_s -> class` | `z_s -> confounder` |
|---|---:|---:|---:|---:|
| Val | 0.7389 | 0.7656 | 0.6831 | 0.9024 |
| Test | 0.7499 | 0.7627 | 0.6962 | 0.9159 |

Interpretation:

- The model does learn the task somewhat, but worst-group accuracy is still low.
- Both latents still carry strong background information.
- `z_s` also still carries substantial class information.
- This is not yet close to the plan target for Waterbirds.

## 3. Main findings

1. The evaluation and probe tooling is now in place, so the latent-separation claims can be checked directly from checkpoints.
2. On the current `ColoredMNIST` implementation, ERM does **not** show the expected shortcut failure. The synthetic benchmark should be treated as the main blocker.
3. Both DC-VAE Colored MNIST runs fail the intended disentanglement criteria:
   - `z_c` still predicts the confounder above chance.
   - `z_s` still predicts the class far above chance.
4. The tuned DC-VAE run did not improve the method in a meaningful way.
5. Waterbirds also shows strong confounder leakage and low worst-group accuracy.

## 4. Recommended next actions

1. Rework the synthetic bias benchmark before more DC-VAE tuning.
   - The current 10-class color protocol is too easy for ERM.
   - A stronger protocol is needed if the goal is to demonstrate spurious-correlation robustness.
2. Run a Waterbirds ERM baseline for a fair Tier-2 comparison.
3. Only after the benchmark issue is fixed, resume:
   - Colored MNIST ablations
   - Bias-strength sweep
   - Additional DC-VAE tuning

## 5. Key artifact paths

- Original DC-VAE Colored MNIST eval: `runs/dc_vae_colored_mnist/eval_report.json`
- Tuned DC-VAE Colored MNIST eval: `runs/dc_vae_colored_mnist_tuned/eval_report.json`
- Waterbirds eval: `runs/dc_vae_waterbirds/eval_report.json`
- ERM baseline log: `runs/colored_mnist_baseline_30ep.log`

