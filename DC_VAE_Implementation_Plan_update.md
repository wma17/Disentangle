# DC-VAE: Disentangled Classification VAE — Implementation Plan

> **Goal:** Train a VAE with two disentangled latent vectors `z_c` (class content) and `z_s` (residual style/structure), where `z_c` feeds a classification head and **only** captures class-relevant information, while `z_s` captures everything else needed for reconstruction. The primary value proposition is **robustness to spurious correlations**: when training data contains biases (e.g., digit-color correlation), `z_c` should learn the true class signal and ignore confounders, making the classifier robust under distribution shift.
>
> **Core failure mode to prevent:** Latent collapse into `z_c` — where `z_c` absorbs all information (including spurious features) and `z_s` becomes uninformative noise.
>
> **Why biased datasets are primary:** On general datasets (vanilla MNIST, CIFAR-10), disentanglement has no unique ground-truth solution — there is no way to verify that `z_s` captures something semantically meaningful. Biased datasets provide known confounders with measurable ground truth, making disentanglement testable and the method's contribution clear.

---

## Table of Contents

1. [Algorithm Overview](#1-algorithm-overview)
2. [Architecture Specification](#2-architecture-specification)
3. [Loss Functions (Priority-Ordered)](#3-loss-functions-priority-ordered)
4. [Anti-Collapse Mechanisms](#4-anti-collapse-mechanisms)
5. [Training Protocol](#5-training-protocol)
6. [Recommended Datasets & Model Configurations](#6-recommended-datasets--model-configurations)
7. [Diagnostic Metrics & Monitoring](#7-diagnostic-metrics--monitoring)
8. [Codebase Structure](#8-codebase-structure)
9. [Detailed Module Specifications](#9-detailed-module-specifications)
10. [Experiment Roadmap](#10-experiment-roadmap)
11. [Known Pitfalls & Solutions](#11-known-pitfalls--solutions)

---

## 1. Algorithm Overview

### 1.1 High-Level Pipeline

```
Input x, label y
       │
       ▼
   ┌────────┐
   │Encoder │──► (μ_c, logvar_c) ──► z_c ~ N(μ_c, σ²_c)  [LOW dim]
   │ E(x)   │──► (μ_s, logvar_s) ──► z_s ~ N(μ_s, σ²_s)  [HIGH dim]
   └────────┘
       │              │                      │
       │              │                      │
       │              ▼                      ▼
       │      ┌──────────────┐       ┌──────────────┐
       │      │ Classifier   │       │  Adversary   │
       │      │ MLP(z_c)→ ŷ  │       │  MLP(GRL(z_s))→ ŷ_adv │
       │      └──────────────┘       └──────────────┘
       │
       ▼
   ┌────────┐
   │Decoder │◄── concat(z_c_masked, z_s)
   │ D(z)   │──► x̂ (reconstruction)
   └────────┘
```

### 1.2 One-Sentence Summary

A split-latent VAE where four complementary mechanisms — **asymmetric bottleneck**, **adversarial class removal**, **cross-covariance decorrelation**, and **stochastic z_c dropout** — prevent z_c from absorbing all information, forcing a clean partition between class-relevant and class-irrelevant factors.

---

## 2. Architecture Specification

### 2.1 Model Variants

We define **three tiers** depending on dataset complexity:

| Tier | Encoder/Decoder | Latent Space | When to Use |
|------|----------------|--------------|-------------|
| **Tier 1: Direct** | Trained-from-scratch CNN/MLP | Image space | MNIST, FashionMNIST, SVHN, simple datasets |
| **Tier 2: Pretrained Backbone** | Frozen pretrained encoder (e.g., ResNet) + learned latent heads | Feature space | CIFAR-10/100, STL-10, medium complexity |
| **Tier 3: Latent-Space** | Frozen pretrained AE/VAE/VQ-VAE + lightweight split network in latent space | Pretrained latent space | CelebA, ImageNet subsets, complex high-res data |

**Recommendation:** Start with **Tier 1** on MNIST/FashionMNIST for debugging, then move to **Tier 2** for real experiments. Use **Tier 3** only when reconstruction quality matters and you have a strong pretrained autoencoder.

### 2.2 Tier 1: Direct (from-scratch CNN-VAE)

```
Encoder (shared trunk):
    Conv2d(C_in, 32, 4, stride=2, padding=1) → BN → ReLU
    Conv2d(32, 64, 4, stride=2, padding=1)   → BN → ReLU
    Conv2d(64, 128, 4, stride=2, padding=1)  → BN → ReLU
    Flatten → Linear(128 * H' * W', 256) → ReLU

    z_c head:  Linear(256, dim_c * 2)  →  split into (μ_c, logvar_c)
    z_s head:  Linear(256, dim_s * 2)  →  split into (μ_s, logvar_s)

Decoder:
    Linear(dim_c + dim_s, 256) → ReLU
    Linear(256, 128 * H' * W') → ReLU → Reshape
    ConvTranspose2d(128, 64, 4, stride=2, padding=1) → BN → ReLU
    ConvTranspose2d(64, 32, 4, stride=2, padding=1)  → BN → ReLU
    ConvTranspose2d(32, C_in, 4, stride=2, padding=1) → Sigmoid

Classifier:
    Linear(dim_c, 64) → ReLU → Dropout(0.3) → Linear(64, num_classes)

Adversary:
    GradientReversalLayer(λ)
    Linear(dim_s, 64) → ReLU → Linear(64, num_classes)
```

### 2.3 Tier 2: Pretrained Backbone

```
Frozen Backbone:
    ResNet-18 (pretrained ImageNet) → remove final FC → output: 512-dim feature

Learned Split Heads (on top of frozen features):
    z_c head:  Linear(512, 128) → ReLU → Linear(128, dim_c * 2)
    z_s head:  Linear(512, 128) → ReLU → Linear(128, dim_s * 2)

Learned Decoder (from latent back to backbone feature space):
    Linear(dim_c + dim_s, 256) → ReLU → Linear(256, 512)
    Loss: MSE between decoded features and original backbone features

    (Optional) Frozen pretrained decoder: backbone features → image
    for visual inspection only, not for gradient computation.

Classifier & Adversary: same as Tier 1
```

**Key insight for Tier 2:** The reconstruction target is the **feature vector** (512-dim), not the image. This is far easier to reconstruct accurately and avoids VAE blurriness entirely. Classification and disentanglement operate in this learned feature-latent space.

### 2.4 Tier 3: Latent-Space (Pretrained AE)

```
Frozen Pretrained AE:
    Encoder_pretrained: x → h  (e.g., 256-dim or spatial latent)
    Decoder_pretrained: h → x̂

Learned Split Network (operates on h):
    h → Encoder_split → (z_c, z_s)
    (z_c, z_s) → Decoder_split → h_reconstructed
    Loss: MSE(h, h_reconstructed)

Everything else: same as Tier 1/2
```

**When to use:** When you already have a good pretrained autoencoder (e.g., from a VQ-VAE, or a diffusion model's encoder) and want to add disentangled classification on top without retraining the whole thing.

### 2.5 Dimensionality Guidelines

| Dataset Complexity | dim_c | dim_s | Ratio |
|-------------------|-------|-------|-------|
| MNIST (10 classes, simple) | 8 | 32 | 1:4 |
| FashionMNIST / SVHN | 16 | 64 | 1:4 |
| CIFAR-10 | 16 | 128 | 1:8 |
| CIFAR-100 | 32 | 128 | 1:4 |
| CelebA (attributes) | 16 | 256 | 1:16 |

**Rule of thumb:** `dim_c ≈ num_classes` to `2 × num_classes`. `dim_s ≥ 4 × dim_c`. The asymmetry is critical — it is the primary mechanism preventing collapse.

---

## 3. Loss Functions (Priority-Ordered)

The total loss is:

```
L = L_recon + α·L_cls + β_c·KL_c + β_s·KL_s + γ·L_adv + δ·L_decorr
```

### Priority 1 (Essential — implement first, always on)

#### 3.1 Reconstruction Loss (`L_recon`)

```python
# For normalized [0,1] image data (Tier 1):
L_recon = F.binary_cross_entropy(x_hat, x, reduction='sum') / batch_size

# For feature-space reconstruction (Tier 2/3):
L_recon = F.mse_loss(h_hat, h, reduction='sum') / batch_size
```

**Notes:**
- BCE for images with Sigmoid output; MSE for feature vectors with linear output.
- Use `reduction='sum'` divided by batch size (not `'mean'` over all pixels) — this keeps the reconstruction loss scale independent of image resolution.
- For colored images where pixel independence is a bad assumption, consider using a learned per-pixel variance or a simple MSE.

#### 3.2 KL Divergence Losses (`KL_c`, `KL_s`)

```python
# Standard closed-form KL for diagonal Gaussian vs N(0,I)
def kl_divergence(mu, logvar):
    # Returns: scalar (summed over latent dims, averaged over batch)
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)

KL_c = kl_divergence(mu_c, logvar_c)
KL_s = kl_divergence(mu_s, logvar_s)
```

**Asymmetric weighting (CRITICAL):**
```python
β_c = 1.0    # Strong regularization on z_c → limits its information capacity
β_s = 0.01   # Weak regularization on z_s → allows it to encode rich information
```

This asymmetry is the **single most important design choice**. A high `β_c` forces z_c to be close to a unit Gaussian, limiting how many bits of information it can carry. With dim_c small and β_c high, z_c can only carry class-level information. Meanwhile, low β_s lets z_s deviate freely from the prior to encode fine-grained reconstruction details.

#### 3.3 Classification Loss (`L_cls`)

```python
logits = classifier(z_c)  # z_c after reparameterization
L_cls = F.cross_entropy(logits, y)
```

**Weight:** `α = 10.0` (high — we want z_c to prioritize classification above all else).

### Priority 2 (Important — implement second, high impact on disentanglement)

#### 3.4 Adversarial Class-Removal Loss (`L_adv`)

The adversary tries to predict class labels from z_s. A gradient reversal layer (GRL) makes the encoder actively *remove* class information from z_s.

```python
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None

def grad_reverse(x, lambda_=1.0):
    return GradientReversal.apply(x, lambda_)

# In forward pass:
z_s_reversed = grad_reverse(z_s, lambda_adv)
logits_adv = adversary(z_s_reversed)
L_adv = F.cross_entropy(logits_adv, y)
```

**Weight:** `γ = 0.5`, ramped from 0 over first 30% of training.

**Adversary architecture:** Should be at least as powerful as the classifier — typically same architecture or slightly larger. If the adversary is too weak, it cannot detect class leakage and the GRL provides no useful gradient.

#### 3.5 Stochastic z_c Dropout

Not a loss term — a training-time modification to the decoder input:

```python
if self.training:
    mask = (torch.rand(z_c.size(0), 1, device=z_c.device) > p_drop).float()
    z_c_input = z_c * mask  # Entire z_c zeroed for some samples
else:
    z_c_input = z_c

z_decoder_input = torch.cat([z_c_input, z_s], dim=-1)
x_hat = decoder(z_decoder_input)
```

**`p_drop = 0.3`**: 30% of the time, the decoder sees only z_s. This creates direct gradient pressure on z_s to be reconstructive.

**Important:** The classification loss is always computed on the **unmasked** z_c. Only the decoder sees the masked version.

### Priority 3 (Recommended — implement third, improves disentanglement quality)

#### 3.6 Cross-Covariance Decorrelation Loss (`L_decorr`)

Penalizes linear correlation between z_c and z_s dimensions:

```python
def cross_covariance_loss(z_c, z_s):
    N = z_c.size(0)
    z_c_centered = z_c - z_c.mean(dim=0, keepdim=True)
    z_s_centered = z_s - z_s.mean(dim=0, keepdim=True)

    # Cross-covariance matrix: (dim_c x dim_s)
    cov = (z_c_centered.T @ z_s_centered) / (N - 1)

    # Squared Frobenius norm
    return (cov ** 2).sum() / (z_c.size(1) * z_s.size(1))  # normalize by matrix size
```

**Weight:** `δ = 1.0`.

**Why not mutual information (MI)?** MI estimators like MINE are notoriously unstable and add a second adversarial training loop. Cross-covariance catches the dominant (linear) dependencies with zero training instability. For most practical purposes, if z_c and z_s are linearly uncorrelated and one is low-dimensional, nonlinear dependencies are small.

### Priority 4 (Optional — for further refinement)

#### 3.7 Total Correlation Penalty on z_c (TC)

Further discourages z_c from encoding non-class information by penalizing redundancy within z_c dimensions. Uses the FactorVAE-style density ratio trick:

```python
# Requires a separate small discriminator D_tc that distinguishes
# q(z_c) from \prod_j q(z_c_j)
# Implementation is heavier — only add if disentanglement metrics plateau.
```

**When to try:** If you observe that z_c dimensions are highly correlated (i.e., class info is spread redundantly across all z_c dims instead of being compact).

#### 3.8 Conditional Entropy Regularizer

Minimize H(z_s | z_c, x) indirectly by encouraging z_s to be deterministic given (z_c, x) — reduces unnecessary randomness in z_s. This is subtle and only relevant if z_s posterior variance is too high.

```python
# Encourage z_s posterior to be tight (low variance) by penalizing logvar_s being too large
L_tight = torch.mean(logvar_s.exp())
```

**Weight:** Small, e.g. `λ_tight = 0.01`. Only add if z_s samples are too noisy for good reconstruction.

---

## 4. Anti-Collapse Mechanisms Summary

| Mechanism | Prevents | How | Priority |
|-----------|----------|-----|----------|
| **Asymmetric dim + β** | z_c absorbing all info | dim_c ≪ dim_s, β_c ≫ β_s | P1 (essential) |
| **z_c dropout** | Decoder ignoring z_s | Zero out z_c 30% of training | P2 (important) |
| **Adversarial GRL** | Class info leaking into z_s | GRL + discriminator on z_s | P2 (important) |
| **Cross-cov decorrelation** | Redundant encoding across z_c, z_s | Penalize cross-covariance matrix | P3 (recommended) |
| **KL annealing** | Posterior collapse in early training | Ramp β from 0 to target | P1 (essential) |

---

## 5. Training Protocol

### 5.1 Three-Phase Schedule

```
Phase 1: VAE Warm-Up (epochs 0 to E1, ~20% of total)
    Active losses: L_recon + β_c(t)·KL_c + β_s(t)·KL_s
    β_c(t): linear ramp 0 → β_c_target
    β_s(t): linear ramp 0 → β_s_target
    z_c dropout: ACTIVE (start from the very beginning)
    Purpose: Learn a meaningful latent structure before classification signal dominates

Phase 2: Full Training (epochs E1 to E2, ~70% of total)
    Active losses: ALL (L_recon + α·L_cls + β_c·KL_c + β_s·KL_s + γ(t)·L_adv + δ·L_decorr)
    γ(t): linear ramp 0 → γ_target over first 30% of Phase 2
    z_c dropout: ACTIVE
    Purpose: Main training with all mechanisms active

Phase 3: Fine-Tuning (epochs E2 to E3, ~10% of total)
    Lower β_c by 30% (let z_c refine class boundaries)
    Freeze adversary (stop its weight updates, keep GRL active)
    Reduce learning rate by 10x
    z_c dropout: reduce p_drop to 0.1
    Purpose: Sharpen classification accuracy without destabilizing disentanglement
```

### 5.2 Optimizer Configuration

```python
# Separate optimizers for main model vs adversary (important for stability)
optimizer_main = torch.optim.Adam(
    list(encoder.parameters()) +
    list(decoder.parameters()) +
    list(classifier.parameters()),
    lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-5
)

optimizer_adv = torch.optim.Adam(
    adversary.parameters(),
    lr=2e-4, betas=(0.5, 0.999)  # lower lr, lower momentum for adversary
)

# Learning rate schedule
scheduler_main = CosineAnnealingLR(optimizer_main, T_max=total_epochs)
```

### 5.3 Training Step (Pseudocode)

```python
def training_step(batch_x, batch_y, global_step):
    # === ENCODE ===
    mu_c, logvar_c, mu_s, logvar_s = encoder(batch_x)
    z_c = reparameterize(mu_c, logvar_c)
    z_s = reparameterize(mu_s, logvar_s)

    # === DECODE (with z_c dropout) ===
    if random() < p_drop:
        z_c_dec = torch.zeros_like(z_c)
    else:
        z_c_dec = z_c
    x_hat = decoder(torch.cat([z_c_dec, z_s], dim=-1))

    # === LOSSES ===
    L_recon = recon_loss(x_hat, batch_x)
    L_kl_c  = kl_divergence(mu_c, logvar_c)
    L_kl_s  = kl_divergence(mu_s, logvar_s)

    # Classification (on UNMASKED z_c)
    L_cls = F.cross_entropy(classifier(z_c), batch_y)

    # Adversary (on z_s with gradient reversal)
    lambda_adv = get_adv_lambda(global_step)  # ramp schedule
    L_adv = F.cross_entropy(adversary(grad_reverse(z_s, lambda_adv)), batch_y)

    # Decorrelation
    L_decorr = cross_covariance_loss(z_c, z_s)

    # Phase-dependent weighting
    beta_c, beta_s = get_kl_weights(global_step)
    gamma = get_adv_weight(global_step)

    # Total loss for main model
    loss_main = (L_recon
                 + alpha * L_cls
                 + beta_c * L_kl_c
                 + beta_s * L_kl_s
                 + gamma * L_adv
                 + delta * L_decorr)

    # Update main model
    optimizer_main.zero_grad()
    loss_main.backward()
    torch.nn.utils.clip_grad_norm_(main_params, max_norm=5.0)
    optimizer_main.step()

    # Update adversary separately (on fresh forward pass of z_s)
    with torch.no_grad():
        _, _, mu_s2, logvar_s2 = encoder(batch_x)
        z_s2 = reparameterize(mu_s2, logvar_s2)
    logits_adv2 = adversary(z_s2.detach())
    loss_adv = F.cross_entropy(logits_adv2, batch_y)
    optimizer_adv.zero_grad()
    loss_adv.backward()
    optimizer_adv.step()

    return {all losses for logging}
```

### 5.4 Default Hyperparameters

```python
config = {
    # Architecture
    "dim_c": 16,
    "dim_s": 64,
    "classifier_hidden": 64,
    "adversary_hidden": 64,

    # Loss weights
    "alpha": 10.0,        # classification
    "beta_c": 1.0,        # KL on z_c
    "beta_s": 0.01,       # KL on z_s (much lower!)
    "gamma": 0.5,         # adversary
    "delta": 1.0,         # decorrelation

    # Anti-collapse
    "p_drop_zc": 0.3,

    # Training
    "batch_size": 128,
    "lr_main": 1e-3,
    "lr_adv": 2e-4,
    "total_epochs": 200,
    "warmup_fraction": 0.2,     # Phase 1
    "finetune_fraction": 0.1,   # Phase 3
    "adv_ramp_fraction": 0.3,   # within Phase 2
    "grad_clip": 5.0,

    # KL annealing
    "kl_anneal_type": "linear",  # or "cyclical"
}
```

---

## 6. Recommended Datasets & Model Configurations

### 6.0 Dataset Philosophy

On a general dataset (vanilla MNIST, CIFAR-10), the split between z_c and z_s has **no unique ground-truth solution**. The model can put any class-irrelevant partition into z_s and satisfy all losses — you cannot verify that z_s captures something semantically meaningful. This makes "disentanglement quality" unmeasurable beyond basic collapse detection.

The framework becomes genuinely testable — and its contribution becomes clear — when the data has **known spurious correlations**. In this setting you can ask concrete, measurable questions:

- Does z_c ignore the confounder? (Probe z_c for confounder → should be at chance.)
- Does z_s encode the confounder? (Probe z_s for confounder → should be high.)
- Is the classifier robust under distribution shift? (Test on unbiased data → accuracy should hold.)

**Therefore: biased datasets are the primary testbed. General datasets are secondary validation.**

### 6.1 Stage 1 — Core Validation: Synthetic Bias (Tier 1)

#### 6.1.1 Colored-MNIST (Primary)

**Construction:**

```python
def make_colored_mnist(mnist_dataset, bias_ratio=0.95, num_colors=10):
    """
    Each digit class is assigned a default color.
    With probability bias_ratio, a sample gets its class's default color.
    With probability (1 - bias_ratio), it gets a random different color.

    Colors: 10 distinct RGB hues (red, blue, green, yellow, cyan, magenta, etc.)
    Applied: Multiply grayscale digit by color vector → 28x28x3.

    Returns:
        images: [N, 3, 28, 28]
        digit_labels: [N]  (the class label for z_c)
        color_labels: [N]  (the confounder label for probing z_s)
    """
```

**Train/test split strategy:**
- **Train set:** `bias_ratio = 0.95` (95% correlation between digit and color). A naive classifier will learn color as a shortcut.
- **Test set (biased):** Same `bias_ratio = 0.95`. For measuring in-distribution accuracy.
- **Test set (unbiased):** `bias_ratio = 0.1` (near-random color assignment). **This is the key evaluation set.** A good z_c classifier should maintain accuracy here; a shortcut-learning classifier will collapse.

**Config:**

```yaml
dataset: colored_mnist
tier: 1
bias_ratio_train: 0.95
bias_ratio_test_biased: 0.95
bias_ratio_test_unbiased: 0.1
dim_c: 8
dim_s: 32
epochs: 50
```

**What you measure (see Section 7.5 for details):**

| Metric | Target | Meaning |
|--------|--------|---------|
| cls_acc (biased test) | > 98% | z_c classifies well in-distribution |
| cls_acc (unbiased test) | > 95% | z_c is robust — ignores color shortcut |
| color_probe on z_c | ~10% (chance) | z_c does NOT encode color |
| color_probe on z_s | > 80% | z_s DOES encode color |
| digit_probe on z_s | ~10% (chance) | z_s does NOT encode digit |

**Baseline comparison:** Train a standard CNN classifier on the same biased data. Its accuracy on the unbiased test set will be much lower (often 30–60%) — this gap is the method's contribution.

#### 6.1.2 Colored-FashionMNIST (Secondary)

Same construction as Colored-MNIST but using FashionMNIST. Harder classes, tests that the method isn't MNIST-specific.

#### 6.1.3 Multi-Bias MNIST (Optional, for completeness)

Add **two** simultaneous confounders: color AND rotation.

```python
def make_multi_bias_mnist(mnist_dataset, color_bias=0.95, rotation_bias=0.90):
    """
    Each digit class is assigned a default color AND a default rotation angle.
    Both are correlated with class label at the specified bias ratios.

    Returns:
        images, digit_labels, color_labels, rotation_labels
    """
```

This tests whether z_s can capture multiple confounders simultaneously.

### 6.2 Stage 2 — Naturalistic Bias (Tier 2)

These datasets have real-world spurious correlations, not synthetic ones.

#### 6.2.1 Waterbirds

**Source:** Sagawa et al. (2020), "Distributionally Robust Neural Networks".

- **Task:** Classify bird type (waterbird vs landbird).
- **Confounder:** Background (water vs land). Training set has 95% correlation (waterbirds on water, landbirds on land).
- **Test:** Evaluate on all 4 group combinations. The method should perform well on minority groups (waterbird-on-land, landbird-on-water).

```yaml
dataset: waterbirds
tier: 2
backbone: ResNet-18 (pretrained, frozen)
dim_c: 8     # binary classification → very small z_c
dim_s: 128
epochs: 100
confounder: background_type  # for probing z_s
```

**Key metric:** Worst-group accuracy (the standard metric for this dataset).

#### 6.2.2 CelebA-Biased (Hair Color → Gender)

- **Task:** Classify hair color (blond vs non-blond).
- **Confounder:** Gender. In CelebA, blond hair is heavily correlated with female.
- **Test:** Worst-group accuracy on (blond, male) group.

```yaml
dataset: celeba_biased
tier: 2
backbone: ResNet-18 (pretrained, frozen)
dim_c: 8
dim_s: 256
epochs: 100
target_attr: Blond_Hair
confounder_attr: Male
```

#### 6.2.3 NICO / NICO++ (Optional, harder)

- **Task:** Classify object category.
- **Confounder:** Context/background (e.g., dogs always on grass in training, tested on snow).
- More diverse and challenging than Waterbirds.

### 6.3 Stage 3 — General Datasets: Compact Representation (Tier 2)

On general datasets **without known bias**, the contribution shifts from "disentanglement" to "z_c is a compact, robust class representation." You cannot verify z_s interpretability, but you can still measure:

- z_c classification accuracy vs. supervised baselines
- z_c compactness (low dim, high accuracy)
- Robustness to common corruptions (CIFAR-10-C)

| Dataset | Classes | Resolution | Purpose |
|---------|---------|------------|---------|
| **CIFAR-10** | 10 | 32×32×3 | General classification baseline |
| **CIFAR-100** | 100 | 32×32×3 | Scaling to many classes |
| **STL-10** | 10 | 96×96×3 | Higher resolution |

**Config:**

```yaml
dataset: cifar10
tier: 2
backbone: ResNet-18 (pretrained, frozen)
dim_c: 16
dim_s: 128
epochs: 100
```

**Framing for these experiments:** "On general data, DC-VAE produces a compact classifier z_c that matches standard baselines while also learning a complementary z_s useful for reconstruction. The disentanglement mechanisms prevent information redundancy between z_c and z_s." This is a weaker claim than the bias-robustness story, but still useful.

### 6.4 Stage 4 — Rich Multi-Label Disentanglement (Tier 2/3)

#### 6.4.1 CelebA (Multi-Attribute)

- **Task:** Multi-label classification on selected attributes (e.g., Smiling, Eyeglasses, Male).
- **z_c encodes:** Selected attributes.
- **z_s encodes:** Identity, pose, lighting — everything else.
- **Evaluation:** Fix z_c, vary z_s → face identity should change but attributes should persist.

```yaml
dataset: celeba_multi
tier: 2 or 3
target_attrs: [Smiling, Eyeglasses, Male, Young, Bangs]
classification: multi-label BCE
dim_c: 32
dim_s: 256
epochs: 100
```

### 6.5 Model Tier Decision Flowchart (Updated)

```
Is the dataset ≤ 32×32 and grayscale/simple color?
  YES → Tier 1 (from-scratch CNN)
        Best for: Colored-MNIST, Multi-Bias MNIST
  NO  ↓

Is the dataset natural images?
  YES → Tier 2 (frozen ResNet backbone, feature-space recon)
        Best for: Waterbirds, CelebA, CIFAR, STL-10
  ↓

Do you need pixel-level generation quality?
  YES → Tier 3 (pretrained AE latent space)
        Best for: CelebA multi-attribute generation
  NO  → Tier 2 (feature-space recon is sufficient)
```

### 6.6 Dataset Construction Module

All biased datasets require a construction step. This should be a dedicated module:

```python
# data/biased_datasets.py

class ColoredMNIST(Dataset):
    """
    Args:
        root: path to MNIST data
        bias_ratio: float, probability of assigning class-correlated color
        split: 'train', 'test_biased', 'test_unbiased'
        num_colors: int, number of distinct colors (default: 10)
        seed: int, for reproducibility

    Returns per __getitem__:
        image: [3, 28, 28] float tensor
        digit_label: int (class label)
        color_label: int (confounder label)
        bias_aligned: bool (whether this sample follows the bias)
    """

class MultiBiasMNIST(Dataset):
    """Same interface, adds rotation_label to returns."""

class Waterbirds(Dataset):
    """
    Wraps the Waterbirds dataset (requires download).
    Returns: image, bird_label, background_label, group_id
    group_id: 0-3 for (waterbird-water, waterbird-land, landbird-water, landbird-land)
    """

class CelebABiased(Dataset):
    """
    Wraps CelebA with specified target_attr and confounder_attr.
    Returns: image, target_label, confounder_label, group_id
    """
```

---

## 7. Diagnostic Metrics & Monitoring

### 7.1 Collapse Detection (check every epoch)

These are **alarms** — if any trigger, something is wrong:

| Metric | How to Compute | Healthy Range | Alarm |
|--------|---------------|---------------|-------|
| **KL(z_s)** | `kl_divergence(mu_s, logvar_s)` | > 1.0 (dataset-dependent) | Drops below 0.5 → z_s collapsing |
| **Active units in z_s** | Count dims where `Var_x[E[z_s_i\|x]] > 0.01` | > 50% of dim_s | < 25% → z_s underutilized |
| **Recon with z_c=0** | Run decoder with z_c zeroed, compute loss | Degrades by < 30% vs full | Degrades by > 60% → z_s not informative |
| **Adversary accuracy** | Accuracy of adversary on val set | Near chance (1/K ± 5%) | > 2/K → class info leaking into z_s |
| **Classifier accuracy** | Accuracy of classifier on val set | Should approach supervised baseline | < random → z_c not learning class info |

### 7.2 Disentanglement Quality (check periodically)

```python
def disentanglement_report(model, val_loader, has_confounder=False):
    """Run every 10 epochs."""

    # 1. z_c → class accuracy (should be high)
    cls_acc = evaluate_classifier(model, val_loader)

    # 2. z_s → class accuracy via a SEPARATELY TRAINED probe
    #    (NOT the adversary — train a fresh MLP on frozen z_s)
    #    This measures residual class info in z_s.
    probe_acc_class = train_linear_probe(model.encoder, val_loader, target="class", use_zs=True)

    # 3. Reconstruction quality with z_c zeroed
    recon_loss_full = evaluate_recon(model, val_loader, zero_zc=False)
    recon_loss_no_zc = evaluate_recon(model, val_loader, zero_zc=True)
    recon_ratio = recon_loss_no_zc / recon_loss_full

    # 4. Cross-covariance magnitude
    cov_magnitude = evaluate_cross_cov(model, val_loader)

    results = {
        "cls_acc": cls_acc,                  # Target: > 95% of supervised baseline
        "probe_class_on_zs": probe_acc_class,# Target: near chance (1/K)
        "recon_ratio": recon_ratio,          # Target: < 1.3 (less than 30% degradation)
        "cross_cov": cov_magnitude,          # Target: < 0.01
    }

    # 5. CONFOUNDER PROBES (only for biased datasets — this is the key measurement)
    if has_confounder:
        confounder_results = confounder_probe_evaluation(model.encoder, val_loader)
        results.update(confounder_results)
        # Adds: zc_confounder_acc (want: chance), zs_confounder_acc (want: high)

    return results
```

### 7.3 Visualization (check periodically)

```python
def generate_visualizations(model, val_loader, dataset_type):
    """Run every 10 epochs. Save to wandb or tensorboard."""

    # 1. Latent traversal: fix z_s, vary z_c across class centroids
    #    → should change class identity, preserve style/confounder
    traversal_zc = latent_traversal(model, vary="z_c")

    # 2. Style transfer: fix z_c, swap z_s between samples
    #    → should change style/confounder, preserve class
    #    For Colored-MNIST: digit stays same, color changes
    style_swap = style_transfer_grid(model, val_loader)

    # 3. t-SNE of z_c colored by class label
    #    → should show clean clusters
    tsne_zc_class = plot_tsne(model, val_loader, use_zc=True, color_by="class")

    # 4. t-SNE of z_c colored by CONFOUNDER label (bias-specific!)
    #    → should show NO clusters by confounder (mixed colors within each class cluster)
    if dataset_type in ["colored_mnist", "waterbirds", "celeba_biased"]:
        tsne_zc_conf = plot_tsne(model, val_loader, use_zc=True, color_by="confounder")

    # 5. t-SNE of z_s colored by confounder label (bias-specific!)
    #    → should show clusters by confounder
    if dataset_type in ["colored_mnist", "waterbirds", "celeba_biased"]:
        tsne_zs_conf = plot_tsne(model, val_loader, use_zs=True, color_by="confounder")

    # 6. t-SNE of z_s colored by class label
    #    → should show NO clusters (mixed, class-independent)
    tsne_zs_class = plot_tsne(model, val_loader, use_zs=True, color_by="class")

    # 7. Reconstruction samples: original | full recon | recon with z_c=0
    recon_comparison = reconstruction_grid(model, val_loader)

    # 8. Confounder swap grid (bias-specific!)
    #    Fix z_c from digit=3, take z_s from samples with different colors
    #    → Should produce digit 3 in each color
    if dataset_type in ["colored_mnist", "waterbirds"]:
        confounder_swap = confounder_swap_grid(model, val_loader)
```

### 7.4 Logging Specification

Log the following at every training step (use wandb or tensorboard):

```python
log_dict = {
    # Individual losses (unweighted)
    "loss/recon": L_recon.item(),
    "loss/kl_c": L_kl_c.item(),
    "loss/kl_s": L_kl_s.item(),
    "loss/cls": L_cls.item(),
    "loss/adv": L_adv.item(),
    "loss/decorr": L_decorr.item(),
    "loss/total": loss_main.item(),

    # Weights (track schedule)
    "schedule/beta_c": beta_c,
    "schedule/beta_s": beta_s,
    "schedule/gamma": gamma,
    "schedule/lambda_adv": lambda_adv,

    # Quick diagnostics
    "diag/cls_acc_train": (logits.argmax(1) == y).float().mean().item(),
    "diag/adv_acc_train": (logits_adv.argmax(1) == y).float().mean().item(),
    "diag/kl_s_value": L_kl_s.item(),  # duplicate for easy alarm panel
    "diag/zc_mean_norm": mu_c.norm(dim=1).mean().item(),
    "diag/zs_mean_norm": mu_s.norm(dim=1).mean().item(),
    "diag/zs_logvar_mean": logvar_s.mean().item(),
}
```

### 7.5 Bias-Specific Evaluation Metrics (CRITICAL for biased datasets)

These metrics are the **primary evidence** that disentanglement is working. They are only computable when confounder labels are available.

#### 7.5.1 Confounder Probes

Train **separate, fresh** linear classifiers (not the adversary) on frozen z_c and z_s to predict the confounder label. This gives a clean, adversary-independent measurement.

```python
def confounder_probe_evaluation(encoder, val_loader, confounder_labels):
    """
    Train 4 linear probes (all on FROZEN representations, 20 epochs each):
      1. z_c → class label       (should be HIGH — z_c is for classification)
      2. z_c → confounder label   (should be at CHANCE — z_c ignores confounder)
      3. z_s → class label        (should be at CHANCE — z_s has no class info)
      4. z_s → confounder label   (should be HIGH — z_s captures confounder)

    Returns dict with all 4 accuracies.
    """
    results = {}

    # Extract all representations
    all_zc, all_zs, all_y, all_c = [], [], [], []
    with torch.no_grad():
        for x, y, c in val_loader:  # c = confounder label
            mu_c, _, mu_s, _ = encoder(x.cuda())
            all_zc.append(mu_c.cpu())
            all_zs.append(mu_s.cpu())
            all_y.append(y)
            all_c.append(c)
    all_zc = torch.cat(all_zc)
    all_zs = torch.cat(all_zs)
    all_y  = torch.cat(all_y)
    all_c  = torch.cat(all_c)

    # Probe 1: z_c → class (sanity check)
    results["zc_class_acc"] = train_probe(all_zc, all_y)

    # Probe 2: z_c → confounder (KEY METRIC — should be near chance)
    results["zc_confounder_acc"] = train_probe(all_zc, all_c)

    # Probe 3: z_s → class (should be near chance)
    results["zs_class_acc"] = train_probe(all_zs, all_y)

    # Probe 4: z_s → confounder (should be high)
    results["zs_confounder_acc"] = train_probe(all_zs, all_c)

    return results
```

#### 7.5.2 Distribution Shift Accuracy Gap

The single most important number: how much does classifier accuracy drop between biased and unbiased test sets?

```python
def bias_robustness_evaluation(model, test_biased_loader, test_unbiased_loader):
    """
    Returns:
        acc_biased: accuracy on test set with same bias as training
        acc_unbiased: accuracy on test set with removed/reversed bias
        gap: acc_biased - acc_unbiased (lower is better, 0 = perfectly robust)

    Also compare against baselines:
        - Standard CNN: will have large gap (e.g., 98% biased, 40% unbiased)
        - DC-VAE: should have small gap (e.g., 98% biased, 95% unbiased)
    """
    acc_biased = evaluate_classifier(model, test_biased_loader)
    acc_unbiased = evaluate_classifier(model, test_unbiased_loader)
    gap = acc_biased - acc_unbiased
    return {"acc_biased": acc_biased, "acc_unbiased": acc_unbiased, "gap": gap}
```

#### 7.5.3 Worst-Group Accuracy (for Waterbirds / CelebA-Biased)

```python
def worst_group_accuracy(model, test_loader):
    """
    Compute accuracy per group (class × confounder combination).
    Report the MINIMUM group accuracy.

    For Waterbirds with 2 classes × 2 backgrounds = 4 groups:
      Group 0: waterbird on water (majority)
      Group 1: waterbird on land  (minority — hardest)
      Group 2: landbird on water  (minority)
      Group 3: landbird on land   (majority)

    A robust classifier should have high worst-group accuracy.
    A shortcut-learning classifier will fail on minority groups.
    """
    group_correct = defaultdict(int)
    group_total = defaultdict(int)

    with torch.no_grad():
        for x, y, confounder, group_id in test_loader:
            preds = model.classify(x.cuda()).argmax(1).cpu()
            for g in group_id.unique():
                mask = group_id == g
                group_correct[g.item()] += (preds[mask] == y[mask]).sum().item()
                group_total[g.item()] += mask.sum().item()

    group_accs = {g: group_correct[g] / group_total[g] for g in group_total}
    return {
        "group_accs": group_accs,
        "worst_group_acc": min(group_accs.values()),
        "avg_acc": sum(group_correct.values()) / sum(group_total.values()),
    }
```

#### 7.5.4 Mutual Information Estimates (Optional, Expensive)

For a more rigorous measurement of information leakage beyond linear probes:

```python
def mi_estimation(z_c, z_s, class_labels, confounder_labels):
    """
    Estimate mutual information using non-parametric methods (e.g., KSG estimator
    from sklearn.feature_selection.mutual_info_classif).

    Compute:
        MI(z_c; confounder)  → should be ~0
        MI(z_s; class)       → should be ~0
        MI(z_c; class)       → should be high
        MI(z_s; confounder)  → should be high
        MI(z_c; z_s)         → should be ~0

    Note: MI estimation on continuous variables is noisy. Use this as a
    supplementary metric, not the primary one. Probes are more reliable.
    """
```

### 7.6 Summary: Complete Evaluation Table

For each experiment on a biased dataset, report this table:

| Metric | DC-VAE | Standard CNN | Ideal |
|--------|--------|-------------|-------|
| Acc (biased test) | ? | ? | High |
| **Acc (unbiased test)** | ? | ? | **High (= biased acc)** |
| **Accuracy gap** | ? | ? | **0** |
| z_c → class probe | ? | N/A | High |
| **z_c → confounder probe** | ? | N/A | **Chance** |
| z_s → class probe | ? | N/A | Chance |
| **z_s → confounder probe** | ? | N/A | **High** |
| Worst-group acc (if applicable) | ? | ? | High |
| Recon quality (full) | ? | N/A | Low loss |
| Recon quality (z_c=0) | ? | N/A | Slightly worse |

The **bolded rows** are the key results. If those are good, the method is working.

---

## 8. Codebase Structure

```
dc_vae/
├── configs/
│   ├── default.yaml              # Default hyperparameters (copy of Section 5.4)
│   ├── colored_mnist.yaml        # Stage 1 primary: Tier 1, Colored-MNIST
│   ├── colored_fashionmnist.yaml # Stage 1 secondary
│   ├── multi_bias_mnist.yaml     # Stage 1 optional: color + rotation
│   ├── waterbirds.yaml           # Stage 2: naturalistic bias
│   ├── celeba_biased.yaml        # Stage 2: CelebA hair-gender bias
│   ├── cifar10.yaml              # Stage 3: general (Tier 2)
│   ├── cifar100.yaml             # Stage 3: scaling
│   └── celeba_multi.yaml         # Stage 4: multi-label disentanglement
│
├── models/
│   ├── encoder.py            # Shared trunk + z_c/z_s heads
│   ├── decoder.py            # Takes concat(z_c, z_s), outputs recon
│   ├── classifier.py         # MLP: z_c → class logits
│   ├── adversary.py          # MLP + GRL: z_s → class logits
│   ├── dc_vae.py             # Main model class (composes all modules)
│   ├── backbones.py          # Pretrained backbone wrappers (Tier 2/3)
│   └── gradient_reversal.py  # GRL autograd function
│
├── losses/
│   ├── reconstruction.py     # BCE / MSE with proper reduction
│   ├── kl_divergence.py      # Gaussian KL with annealing support
│   ├── decorrelation.py      # Cross-covariance penalty
│   └── combined.py           # Assembles total loss with phase scheduling
│
├── training/
│   ├── trainer.py            # Main training loop with 3-phase scheduling
│   ├── schedulers.py         # KL annealing, adversary ramp, LR schedules
│   └── optimizers.py         # Separate optimizer setup for main + adversary
│
├── evaluation/
│   ├── metrics.py            # Collapse detection, disentanglement metrics
│   ├── probes.py             # Linear probe training (class & confounder probes)
│   ├── bias_metrics.py       # Bias-specific: accuracy gap, worst-group acc, MI
│   ├── visualizations.py     # t-SNE, traversals, style swap, recon grids
│   ├── confounder_viz.py     # Confounder swap grids, t-SNE colored by confounder
│   └── evaluate.py           # Full evaluation pipeline
│
├── data/
│   ├── datasets.py           # General dataset loading (CIFAR, etc.)
│   ├── biased_datasets.py    # ColoredMNIST, MultiBiasMNIST, Waterbirds, CelebABiased
│   ├── transforms.py         # Augmentation configs per dataset
│   └── group_utils.py        # Group construction (class × confounder), balanced sampling
│
├── baselines/
│   ├── standard_cnn.py       # Standard CNN classifier (for gap comparison)
│   └── erm_baseline.py       # ERM baseline on same biased data
│
├── utils/
│   ├── logging.py            # wandb / tensorboard setup
│   ├── checkpointing.py      # Save/load with config
│   └── config.py             # YAML config loading + CLI override
│
├── train.py                  # Entry point: python train.py --config configs/colored_mnist.yaml
├── evaluate.py               # Entry point: python evaluate.py --checkpoint path/to/ckpt
├── run_baselines.py          # Entry point: train standard CNN baselines for comparison
└── requirements.txt
```

---

## 9. Detailed Module Specifications

### 9.1 `models/dc_vae.py` — Main Model

```python
class DCVAE(nn.Module):
    """
    Attributes:
        encoder: Encoder module (shared trunk + z_c/z_s heads)
        decoder: Decoder module
        classifier: MLP classification head
        adversary: MLP adversary head (with internal GRL)
        p_drop_zc: float, probability of zeroing z_c during training

    forward(x, y=None) returns dict:
        x_hat: reconstructed input
        mu_c, logvar_c: z_c posterior params
        mu_s, logvar_s: z_s posterior params
        z_c, z_s: sampled latents
        logits_cls: classifier output
        logits_adv: adversary output

    Methods:
        encode(x) → (mu_c, logvar_c, mu_s, logvar_s)
        decode(z_c, z_s) → x_hat
        reparameterize(mu, logvar) → z
        compute_losses(outputs, x, y, step, config) → dict of individual losses + total
    """
```

### 9.2 `models/gradient_reversal.py`

```python
class GradientReversalFunction(torch.autograd.Function):
    """
    Forward: identity
    Backward: negate gradients, scale by lambda

    Usage: GradientReversalFunction.apply(tensor, lambda_value)
    """

class GradientReversalLayer(nn.Module):
    """
    Wraps GradientReversalFunction as a nn.Module.
    lambda_ can be updated during training (for ramp schedule).
    """
```

### 9.3 `losses/combined.py`

```python
class CombinedLoss:
    """
    Manages all loss components with phase-aware weighting.

    __init__(config):
        Stores all target weights, annealing schedules.

    __call__(outputs, x, y, global_step, current_phase) → dict:
        Computes each loss term.
        Applies phase-dependent weights.
        Returns dict with:
            - Each individual loss (unweighted, for logging)
            - Each weighted loss
            - Total loss (for backward)

    get_current_weights(global_step) → dict:
        Returns current alpha, beta_c, beta_s, gamma, delta
        based on annealing schedule and training phase.
    """
```

### 9.4 `training/trainer.py`

```python
class Trainer:
    """
    Main training loop.

    __init__(model, train_loader, val_loader, config):
        Sets up optimizers, schedulers, logging, checkpointing.

    train():
        Main loop over epochs.
        Calls self._determine_phase(epoch) to get current phase.
        Calls self._train_epoch() and self._validate_epoch().
        Runs collapse detection after each epoch.
        Runs full disentanglement report every N epochs.
        Saves checkpoints.

    _train_epoch():
        For each batch:
            1. Forward pass through DCVAE
            2. Compute combined loss
            3. Update main optimizer (encoder + decoder + classifier)
            4. Update adversary optimizer (separate forward pass on detached z_s)
            5. Log all metrics

    _validate_epoch():
        Compute val losses + classifier accuracy + adversary accuracy.
        Check collapse alarms.

    _determine_phase(epoch) → str:
        Returns 'warmup', 'full', or 'finetune' based on epoch count.

    _check_collapse_alarms(val_metrics) → list[str]:
        Returns list of triggered alarms (empty if healthy).
    """
```

### 9.5 `evaluation/probes.py`

```python
def train_linear_probe(representations, labels, epochs=20, hidden_dim=None):
    """
    Train a fresh classifier on FROZEN representations.
    If hidden_dim is None → linear probe. Otherwise → 1-hidden-layer MLP probe.

    Args:
        representations: [N, D] tensor (detached, on CPU)
        labels: [N] tensor of integer labels
        epochs: training epochs for the probe
        hidden_dim: if set, use MLP probe instead of linear

    Returns: accuracy (float)
    """

def confounder_probe_evaluation(encoder, val_loader):
    """
    Train 4 independent probes on frozen z_c and z_s representations
    to measure class and confounder information in each latent.

    Requires val_loader to yield (image, class_label, confounder_label).

    Returns dict:
        zc_class_acc:      float  (should be HIGH)
        zc_confounder_acc: float  (should be at CHANCE)
        zs_class_acc:      float  (should be at CHANCE)
        zs_confounder_acc: float  (should be HIGH)

    These 4 numbers are the primary disentanglement evidence.
    """
```

### 9.6 `evaluation/bias_metrics.py`

```python
def bias_robustness_evaluation(model, test_biased_loader, test_unbiased_loader):
    """
    Compute accuracy gap between biased and unbiased test sets.
    Returns: acc_biased, acc_unbiased, gap
    """

def worst_group_accuracy(model, test_loader):
    """
    Compute per-group accuracy (class × confounder combinations).
    Returns: per-group dict, worst-group acc, average acc.
    Requires test_loader to yield (image, class_label, confounder_label, group_id).
    """

def bias_strength_sweep(model_class, config, bias_ratios, seeds=3):
    """
    Train model at each bias_ratio, evaluate on unbiased test set.
    Run multiple seeds for error bars.
    Returns: dict mapping bias_ratio → (mean_unbiased_acc, std).
    Also runs standard CNN baseline at each ratio for comparison.
    """
```

### 9.7 `data/biased_datasets.py`

```python
class ColoredMNIST(Dataset):
    """
    MNIST digits with class-correlated colors.

    Args:
        root: path to MNIST data
        train: bool
        bias_ratio: float in [0, 1], correlation between digit and color
        seed: int for reproducibility

    Returns per __getitem__:
        image:        [3, 28, 28] float tensor (colored digit)
        digit_label:  int (0-9, the TRUE class label)
        color_label:  int (0-9, the CONFOUNDER label)
        bias_aligned: bool (True if this sample follows the correlation)

    Construction:
        - Assign each digit class a canonical color (digit 0 → red, etc.)
        - For each sample: with prob bias_ratio, use canonical color;
          otherwise, sample a uniformly random DIFFERENT color.
        - Color application: expand grayscale to RGB by multiplying
          the grayscale image with a color vector.
    """

class Waterbirds(Dataset):
    """
    Waterbird/landbird classification with spurious background correlation.
    Requires downloading the dataset (see Sagawa et al. 2020).

    Returns: image, bird_label, background_label, group_id
    group_id encodes the 4 combinations of (bird_type, background_type).
    """

class CelebABiased(Dataset):
    """
    CelebA with specified target attribute and confounder attribute.

    Args:
        target_attr: str (e.g., 'Blond_Hair')
        confounder_attr: str (e.g., 'Male')

    Returns: image, target_label, confounder_label, group_id
    """
```

---

## 10. Experiment Roadmap

### Experiment 0: Baseline — Standard CNN on Biased Data

**Goal:** Establish the failure mode that DC-VAE is designed to solve. This baseline is essential — without it you have no gap to demonstrate.

```yaml
model: Standard CNN (same encoder architecture as DC-VAE Tier 1, + FC classifier)
dataset: Colored-MNIST (bias_ratio=0.95)
epochs: 30
```

**Expected results:**

| Metric | Standard CNN |
|--------|-------------|
| Acc (biased test, 0.95) | ~99% |
| Acc (unbiased test, 0.1) | ~30–60% |
| Accuracy gap | ~40–70% |

This gap is the problem statement. Save these numbers — every DC-VAE result is compared against them.

**Also run:** Same baseline on Colored-FashionMNIST and (later) Waterbirds.

### Experiment 1: Core Validation (Colored-MNIST, Tier 1)

**Goal:** Demonstrate that DC-VAE produces a classifier robust to the color confounder while cleanly separating digit and color information into z_c and z_s.

```yaml
dataset: colored_mnist
bias_ratio_train: 0.95
tier: 1
dim_c: 8
dim_s: 32
epochs: 50
```

**Success criteria (all must pass):**

| Metric | Target | Failure threshold |
|--------|--------|-------------------|
| cls_acc (biased test) | > 97% | < 90% |
| **cls_acc (unbiased test)** | **> 93%** | **< 80%** |
| **accuracy gap** | **< 5%** | **> 15%** |
| z_c → confounder probe | < 15% (chance=10%) | > 25% |
| z_s → confounder probe | > 80% | < 50% |
| z_s → class probe | < 15% (chance=10%) | > 25% |
| KL(z_s) | > 1.0 | < 0.5 |

**Visualizations to generate:**
1. t-SNE of z_c, colored by digit → should show 10 clusters.
2. t-SNE of z_c, colored by color → should show NO color clustering (colors mixed within digit clusters).
3. t-SNE of z_s, colored by color → should show 10 color clusters.
4. t-SNE of z_s, colored by digit → should show NO digit clustering.
5. Confounder swap grid: fix z_c (digit=3), vary z_s from different colors → should produce digit 3 in each color.
6. Reconstruction comparison: original | full recon | recon with z_c=0.

**If this experiment fails:** Do not proceed. Debug using the pitfall solutions in Section 11. The most likely issues are: β_c too low (z_c absorbs color), z_c dropout rate too low (decoder ignores z_s), or adversary too weak (class info leaks into z_s).

### Experiment 2: Ablation Study (Colored-MNIST, Tier 1)

**Goal:** Confirm each anti-collapse mechanism contributes. Run 6 variants on the same Colored-MNIST setup.

| Variant | z_c dropout | Adversary | Decorrelation | Asymmetric β | Expected failure mode |
|---------|:-----------:|:---------:|:-------------:|:------------:|----------------------|
| Full DC-VAE | ✓ | ✓ | ✓ | ✓ | — (should work) |
| No dropout | ✗ | ✓ | ✓ | ✓ | z_s collapse, high recon_ratio |
| No adversary | ✓ | ✗ | ✓ | ✓ | Color leaks into z_c |
| No decorrelation | ✓ | ✓ | ✗ | ✓ | Redundant color info in both z_c and z_s |
| Symmetric β | ✓ | ✓ | ✓ | ✗ (β_c=β_s=0.1) | z_c absorbs everything |
| No VAE (AE) | ✓ | ✓ | ✓ | N/A (no KL) | May still work but z_s less structured |

**Report for each variant:** The full evaluation table from Section 7.6.

**Key comparisons:**
- "No adversary" should have higher z_c→confounder probe (color leaking into z_c).
- "Symmetric β" should have lower z_s→confounder probe and higher z_c→confounder probe.
- "No dropout" should have higher recon_ratio (decoder ignores z_s).

### Experiment 3: Bias Strength Sweep (Colored-MNIST, Tier 1)

**Goal:** Test sensitivity to bias strength. How strong does the bias need to be before the method matters?

```yaml
bias_ratios: [0.999, 0.99, 0.95, 0.90, 0.80, 0.50]
# All tested against unbiased test set (bias_ratio=0.1)
```

**Plot:** Unbiased test accuracy vs. bias_ratio for both DC-VAE and standard CNN baseline. The gap between the two curves is the method's contribution. At low bias (0.50), both should be similar. At high bias (0.999), the gap should be large.

### Experiment 4: Harder Synthetic Bias (Colored-FashionMNIST, Tier 1)

**Goal:** Verify the method transfers to harder classes. Same setup as Experiment 1 but on FashionMNIST.

```yaml
dataset: colored_fashionmnist
bias_ratio_train: 0.95
dim_c: 16
dim_s: 64
epochs: 80
```

**Expected:** Slightly lower absolute accuracy than MNIST (FashionMNIST is harder), but the accuracy gap should still be small (< 10%).

### Experiment 5: Naturalistic Bias — Waterbirds (Tier 2)

**Goal:** Demonstrate the method works with real-world spurious correlations, not just synthetic color injection.

```yaml
dataset: waterbirds
tier: 2
backbone: ResNet-18 (pretrained ImageNet, frozen)
dim_c: 8      # binary classification
dim_s: 128
epochs: 100
```

**Key metric:** Worst-group accuracy.

| Metric | DC-VAE | ERM Baseline | Target |
|--------|--------|-------------|--------|
| Average accuracy | ? | ~95% | > 90% |
| **Worst-group accuracy** | ? | ~60-70% | **> 85%** |

**Compare against:** ERM baseline (standard ResNet fine-tuned on same data), and published results from Group DRO (Sagawa et al., 2020) if available.

### Experiment 6: Naturalistic Bias — CelebA Hair Color (Tier 2)

**Goal:** Multi-group naturalistic bias on a richer dataset.

```yaml
dataset: celeba_biased
tier: 2
backbone: ResNet-18 (pretrained, frozen)
target_attr: Blond_Hair
confounder_attr: Male
dim_c: 8
dim_s: 256
epochs: 100
```

**Key metric:** Worst-group accuracy on (Blond, Male) group.

### Experiment 7: General Dataset — CIFAR-10 (Tier 2)

**Goal:** Show the method doesn't harm performance on unbiased data, and produces a compact, useful z_c.

```yaml
dataset: cifar10
tier: 2
backbone: ResNet-18 (pretrained, frozen)
dim_c: 16
dim_s: 128
epochs: 100
```

**Framing:** On general data, we can't measure confounder separation (no known confounder). Instead, report:
- z_c classification accuracy vs. linear-probe-on-ResNet-features baseline
- z_c dimensionality (16-dim achieving similar accuracy as 512-dim features = useful compression)
- Robustness to common corruptions (evaluate on CIFAR-10-C at various severities)
- Reconstruction quality of z_s path

### Experiment 8: Multi-Label Disentanglement — CelebA (Tier 2/3, Optional)

**Goal:** Show the framework extends to multi-label settings with multiple attributes in z_c.

```yaml
dataset: celeba_multi
target_attrs: [Smiling, Eyeglasses, Male, Young, Bangs]
classification: multi-label BCE
dim_c: 32
dim_s: 256
epochs: 100
```

**Evaluation:** For each target attribute, check that z_c encodes it and z_s does not. For non-target attributes (e.g., identity), check that z_s encodes them. Swap z_s between faces while keeping z_c fixed → attributes should persist, identity should change.

### Experiment Summary Table

| # | Dataset | Tier | Purpose | Key Metric |
|---|---------|------|---------|------------|
| 0 | Colored-MNIST | 1 | Baseline failure | Accuracy gap |
| **1** | **Colored-MNIST** | **1** | **Core validation** | **Unbiased acc + probe separation** |
| **2** | **Colored-MNIST** | **1** | **Ablation** | **Per-mechanism contribution** |
| 3 | Colored-MNIST | 1 | Bias strength sweep | Gap vs. bias_ratio curve |
| 4 | Colored-FashionMNIST | 1 | Harder classes | Unbiased acc gap |
| **5** | **Waterbirds** | **2** | **Naturalistic bias** | **Worst-group accuracy** |
| **6** | **CelebA-Biased** | **2** | **Naturalistic bias** | **Worst-group accuracy** |
| 7 | CIFAR-10 | 2 | General (no bias) | Compact z_c quality |
| 8 | CelebA Multi | 2/3 | Multi-label | Per-attribute probe scores |

**Bolded experiments** are the core results. The rest are supporting evidence.

---

## 11. Known Pitfalls & Solutions

### Pitfall 1: z_s collapses despite all mechanisms

**Symptoms:** KL(z_s) → 0, few active units in z_s, recon degrades equally with/without z_c.

**Solutions (try in order):**
1. Lower `β_s` further (try 0.001 or even 0.0).
2. Increase `p_drop_zc` (try 0.5).
3. Add a **z_s-only reconstruction** auxiliary loss: periodically compute `L_recon(decode(0, z_s), x)` and add it with small weight.
4. Use cyclical KL annealing instead of linear (helps break out of local optima).

### Pitfall 2: Adversary wins (class info still in z_s)

**Symptoms:** Adversary accuracy on z_s stays well above chance.

**Solutions:**
1. Increase `γ` (adversary weight via GRL).
2. Make adversary stronger (more layers, wider).
3. Add a **mutual information penalty** (replace or supplement cross-covariance with a MINE-based estimator — heavier but catches nonlinear dependencies).

### Pitfall 3: Classification accuracy is low

**Symptoms:** Classifier on z_c underperforms a standard classifier.

**Solutions:**
1. Lower `β_c` (z_c is over-regularized, can't hold enough class info).
2. Increase `dim_c` slightly.
3. Increase `α` (classification weight).
4. Check that the encoder trunk is expressive enough (add layers or use a pretrained backbone).

### Pitfall 4: Training instability (loss oscillations)

**Symptoms:** Total loss oscillates, adversary loss diverges.

**Solutions:**
1. Reduce adversary learning rate.
2. Ramp `γ` more slowly.
3. Add gradient clipping (max_norm=5.0).
4. Use spectral normalization on the adversary.

### Pitfall 5: VAE reconstruction is too blurry (Tier 1)

**Symptoms:** Reconstructions are blurry, especially on CIFAR-10.

**Solutions:**
1. **Switch to Tier 2** — this is the primary recommendation. Feature-space reconstruction avoids blurriness entirely.
2. If you must stay in image space: replace the Gaussian decoder with a learned-variance Gaussian (predict both μ and σ per pixel), or switch to a Laplace decoder. This doesn't fix blurriness but properly accounts for it.
3. For visual quality (not training): add a lightweight post-hoc decoder (e.g., a small U-Net or a few PixelShuffle layers) trained after the main model, with z_c and z_s frozen.

---

## Appendix A: Key References

**Disentangled VAEs:**
- **β-VAE**: Higgins et al. (2017) — Disentangled VAE via stronger KL.
- **FactorVAE**: Kim & Mnih (2018) — Total correlation penalty.
- **Adversarial Autoencoders**: Makhzani et al. (2015) — Adversarial regularization in latent space.
- **Conditional generation with split latents**: Kingma et al. (2014) — M2 model (semi-supervised VAE with y and z).
- **Multi-Level VAE**: Bouchacourt et al. (2018) — Group-level vs instance-level latents.

**Gradient reversal & domain adaptation:**
- **Domain Adversarial Neural Networks (DANN)**: Ganin et al. (2016) — Gradient reversal layer.

**Bias robustness & spurious correlations:**
- **Group DRO**: Sagawa et al. (2020) — Distributionally robust optimization; introduces Waterbirds dataset.
- **Colored-MNIST**: Arjovsky et al. (2019) — Invariant Risk Minimization; introduces the colored MNIST protocol.
- **Just Train Twice (JTT)**: Liu et al. (2021) — Identifies and upweights minority group samples.
- **Correct-N-Contrast**: Zhang et al. (2022) — Contrastive debiasing without group labels.
- **Spurious Features Everywhere**: Tiwari & Shenoy (2023) — Survey of spurious correlation benchmarks.

## Appendix B: Quick-Start Checklist for Code Agent

```
=== PHASE A: Core Implementation ===
[ ] Set up project structure (Section 8)
[ ] Implement GRL (Section 9.2) — standalone function, unit test it
[ ] Implement Encoder with two heads (Section 2.2)
[ ] Implement Decoder
[ ] Implement Classifier MLP
[ ] Implement Adversary MLP (using GRL)
[ ] Implement DCVAE model class (Section 9.1) with z_c dropout
[ ] Implement individual losses (Section 3, Priority 1-3)
[ ] Implement CombinedLoss with phase scheduling (Section 9.3)
[ ] Implement Trainer with 3-phase schedule (Section 9.4)
[ ] Implement collapse detection metrics (Section 7.1)
[ ] Set up logging (wandb or tensorboard)

=== PHASE B: Biased Dataset Infrastructure ===
[ ] Implement ColoredMNIST dataset class (Section 6.1.1 + 6.6)
    - Train set with configurable bias_ratio
    - Biased test set (same bias_ratio)
    - Unbiased test set (bias_ratio=0.1)
    - Returns: image, digit_label, color_label, bias_aligned
[ ] Implement confounder probe evaluation (Section 7.5.1)
    - 4 probes: z_c→class, z_c→confounder, z_s→class, z_s→confounder
[ ] Implement bias robustness evaluation (Section 7.5.2)
    - Accuracy gap between biased and unbiased test sets
[ ] Implement visualization suite with confounder coloring (Section 7.3)
    - t-SNE colored by class AND by confounder (both z_c and z_s)
    - Confounder swap grid

=== PHASE C: Baseline + Core Experiment ===
[ ] Implement standard CNN baseline (baselines/standard_cnn.py)
[ ] Run Experiment 0: Standard CNN on Colored-MNIST (establish failure)
[ ] Run Experiment 1: DC-VAE on Colored-MNIST (core validation)
[ ] Verify all success criteria from Experiment 1 table
[ ] Generate all 6 visualization types from Experiment 1
[ ] If Exp 1 fails → debug using Section 11 pitfalls, do NOT proceed

=== PHASE D: Ablation + Analysis ===
[ ] Run Experiment 2: 6-variant ablation on Colored-MNIST
[ ] Run Experiment 3: Bias strength sweep (6 bias ratios)
[ ] Run Experiment 4: Colored-FashionMNIST

=== PHASE E: Naturalistic Bias (Tier 2) ===
[ ] Implement Tier 2 backbone (Section 2.3)
[ ] Implement Waterbirds dataset loader (Section 6.2.1)
[ ] Implement worst-group accuracy metric (Section 7.5.3)
[ ] Run Experiment 5: Waterbirds
[ ] Implement CelebA-Biased dataset loader (Section 6.2.2)
[ ] Run Experiment 6: CelebA-Biased

=== PHASE F: General + Extension (Optional) ===
[ ] Run Experiment 7: CIFAR-10 (general dataset, Tier 2)
[ ] Run Experiment 8: CelebA multi-label (Tier 2/3)
```
