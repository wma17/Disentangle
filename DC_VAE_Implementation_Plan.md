# DC-VAE: Disentangled Classification VAE — Implementation Plan

> **Goal:** Train a VAE with two disentangled latent vectors `z_c` (class content) and `z_s` (residual style/structure), where `z_c` feeds a classification head and **only** captures class-relevant information, while `z_s` captures everything else needed for reconstruction.
>
> **Core failure mode to prevent:** Latent collapse into `z_c` — where `z_c` absorbs all information and `z_s` becomes uninformative noise.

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

### 6.1 Development / Debugging (Tier 1)

| Dataset | Classes | Resolution | Why |
|---------|---------|------------|-----|
| **MNIST** | 10 | 28×28×1 | Fastest iteration. Clear class structure. Easy to visualize z_s (stroke style, thickness, slant). |
| **FashionMNIST** | 10 | 28×28×1 | Harder than MNIST, still fast. z_s should capture texture, shape details beyond class. |

**Config:** Tier 1 (from-scratch CNN), dim_c=8, dim_s=32, ~50 epochs to converge.

**Validation check:** After training on MNIST, swap digits between classes by fixing z_c and varying z_s. You should see the same digit class rendered in different styles.

### 6.2 Primary Experiments (Tier 2)

| Dataset | Classes | Resolution | Why |
|---------|---------|------------|-----|
| **CIFAR-10** | 10 | 32×32×3 | Standard benchmark. Complex enough that naive approaches fail. |
| **SVHN** | 10 | 32×32×3 | Real-world digit recognition. Has diverse backgrounds (good z_s test). |
| **STL-10** | 10 | 96×96×3 | Higher resolution, tests scaling. |

**Config:** Tier 2 (frozen ResNet-18 backbone), dim_c=16, dim_s=128, ~100 epochs.

**Why Tier 2 here:** Direct VAE reconstruction of CIFAR-10 is notoriously blurry. By working in feature space, you sidestep this entirely — the disentanglement experiments aren't confounded by poor reconstruction.

### 6.3 Scaling / Publication-Ready (Tier 2 or 3)

| Dataset | Classes | Resolution | Why |
|---------|---------|------------|-----|
| **CIFAR-100** | 100 | 32×32×3 | Many classes, tests whether z_c scales. |
| **CelebA** | 40 binary attributes | 218×178×3 | Rich multi-label. z_s should capture identity, z_c should capture selected attributes. |
| **Tiny ImageNet** | 200 | 64×64×3 | Diversity + scale stress test. |

**Config for CelebA:** Choose a subset of attributes for z_c (e.g., "Smiling", "Male", "Eyeglasses"). Use multi-label BCE for L_cls. dim_c=32, dim_s=256. This is where Tier 3 (pretrained VAE latent space) may be warranted for good visual reconstructions.

### 6.4 Model Tier Decision Flowchart

```
Is the dataset ≤ 32×32 and grayscale?
  YES → Tier 1 (from-scratch CNN)
  NO  ↓

Do you need pixel-level reconstruction quality?
  NO  → Tier 2 (frozen backbone, feature-space recon)
  YES ↓

Do you have a pretrained autoencoder for this domain?
  YES → Tier 3 (latent-space split network)
  NO  → Tier 2 (accept feature-space recon; pixel recon is secondary to disentanglement)
```

**General recommendation:** Use **Tier 2** as the default. It gives you clean disentanglement experiments without fighting VAE blurriness. Only move to Tier 3 if the downstream application specifically requires pixel-level generation.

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
def disentanglement_report(model, val_loader):
    """Run every 10 epochs."""

    # 1. z_c → class accuracy (should be high)
    cls_acc = evaluate_classifier(model, val_loader)

    # 2. z_s → class accuracy via a SEPARATELY TRAINED probe
    #    (NOT the adversary — train a fresh MLP on frozen z_s)
    #    This measures residual class info in z_s.
    probe_acc = train_linear_probe(model.encoder, val_loader, use_zs=True)

    # 3. Reconstruction quality with z_c zeroed
    recon_loss_full = evaluate_recon(model, val_loader, zero_zc=False)
    recon_loss_no_zc = evaluate_recon(model, val_loader, zero_zc=True)
    recon_ratio = recon_loss_no_zc / recon_loss_full

    # 4. Cross-covariance magnitude
    cov_magnitude = evaluate_cross_cov(model, val_loader)

    return {
        "cls_acc": cls_acc,           # Target: > 95% of supervised baseline
        "probe_acc_zs": probe_acc,    # Target: near chance (1/K)
        "recon_ratio": recon_ratio,   # Target: < 1.3 (less than 30% degradation)
        "cross_cov": cov_magnitude,   # Target: < 0.01
    }
```

### 7.3 Visualization (check periodically)

```python
def generate_visualizations(model, val_loader):
    """Run every 10 epochs. Save to wandb or tensorboard."""

    # 1. Latent traversal: fix z_s, vary z_c across class centroids
    #    → should change class identity, preserve style
    traversal_zc = latent_traversal(model, vary="z_c")

    # 2. Style transfer: fix z_c, swap z_s between samples
    #    → should change style (color, texture, pose), preserve class
    style_swap = style_transfer_grid(model, val_loader)

    # 3. t-SNE of z_c colored by class label
    #    → should show clean clusters
    tsne_zc = plot_tsne(model, val_loader, use_zc=True)

    # 4. t-SNE of z_s colored by class label
    #    → should show NO clusters (mixed, class-independent)
    tsne_zs = plot_tsne(model, val_loader, use_zs=True)

    # 5. Reconstruction samples: original | full recon | recon with z_c=0
    recon_comparison = reconstruction_grid(model, val_loader)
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

---

## 8. Codebase Structure

```
dc_vae/
├── configs/
│   ├── default.yaml          # Default hyperparameters (copy of Section 5.4)
│   ├── mnist.yaml            # Tier 1, MNIST-specific overrides
│   ├── fashionmnist.yaml
│   ├── cifar10.yaml          # Tier 2
│   ├── cifar100.yaml
│   └── celeba.yaml           # Tier 2/3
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
│   ├── probes.py             # Linear probe training (for z_s class leakage)
│   ├── visualizations.py     # t-SNE, traversals, style swap, recon grids
│   └── evaluate.py           # Full evaluation pipeline
│
├── data/
│   ├── datasets.py           # Dataset loading (MNIST, CIFAR, CelebA, etc.)
│   └── transforms.py         # Augmentation configs per dataset
│
├── utils/
│   ├── logging.py            # wandb / tensorboard setup
│   ├── checkpointing.py      # Save/load with config
│   └── config.py             # YAML config loading + CLI override
│
├── train.py                  # Entry point: python train.py --config configs/cifar10.yaml
├── evaluate.py               # Entry point: python evaluate.py --checkpoint path/to/ckpt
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
def train_linear_probe(encoder, val_loader, use_zs=True, epochs=20):
    """
    Train a fresh linear classifier on FROZEN z_s (or z_c) representations.
    This gives a clean measurement of how much class info is in z_s,
    independent of the adversary's capacity.

    Returns: accuracy (float)

    If use_zs=True and accuracy >> 1/K: class info is leaking into z_s.
    """
```

---

## 10. Experiment Roadmap

### Experiment 1: Sanity Check (MNIST, Tier 1)

**Goal:** Verify that the code works and disentanglement is achievable on an easy dataset.

```yaml
dataset: MNIST
tier: 1
dim_c: 8
dim_s: 32
epochs: 50
expected:
  cls_acc: "> 98%"
  probe_acc_zs: "< 15%"  # chance is 10%
  recon_ratio: "< 1.3"
```

**What to check:**
- t-SNE of z_c shows 10 clean clusters.
- t-SNE of z_s is a mixed cloud (no clusters).
- Style-swap grid shows digit identity preserved when swapping z_s.

### Experiment 2: Ablation Study (FashionMNIST, Tier 1)

**Goal:** Confirm each mechanism contributes. Run 5 variants:

| Variant | z_c dropout | Adversary | Decorrelation | Asymmetric β |
|---------|:-----------:|:---------:|:-------------:|:------------:|
| Full DC-VAE | ✓ | ✓ | ✓ | ✓ |
| No dropout | ✗ | ✓ | ✓ | ✓ |
| No adversary | ✓ | ✗ | ✓ | ✓ |
| No decorrelation | ✓ | ✓ | ✗ | ✓ |
| Symmetric β | ✓ | ✓ | ✓ | ✗ (β_c = β_s = 0.1) |

**Metrics to compare:** cls_acc, probe_acc_zs, recon_ratio, cross_cov.

### Experiment 3: Main Results (CIFAR-10, Tier 2)

**Goal:** Demonstrate the method works on a real dataset with a pretrained backbone.

```yaml
dataset: CIFAR-10
tier: 2
backbone: ResNet-18 (pretrained ImageNet, frozen)
dim_c: 16
dim_s: 128
epochs: 100
expected:
  cls_acc: "> 90%"       # compare to linear probe on ResNet features (~91%)
  probe_acc_zs: "< 15%"  # chance is 10%
```

### Experiment 4: Scaling (CIFAR-100, Tier 2)

**Goal:** Test with many classes.

```yaml
dataset: CIFAR-100
tier: 2
dim_c: 32
dim_s: 128
epochs: 150
```

### Experiment 5: Rich Disentanglement (CelebA, Tier 2/3)

**Goal:** Multi-label setting. Choose 5 attributes for z_c, remaining variance in z_s.

```yaml
dataset: CelebA
tier: 2 or 3
classification: multi-label BCE on selected attributes
dim_c: 32
dim_s: 256
epochs: 100
```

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

- **β-VAE**: Higgins et al. (2017) — Disentangled VAE via stronger KL.
- **FactorVAE**: Kim & Mnih (2018) — Total correlation penalty.
- **Adversarial Autoencoders**: Makhzani et al. (2015) — Adversarial regularization in latent space.
- **Domain Adversarial Neural Networks (DANN)**: Ganin et al. (2016) — Gradient reversal layer.
- **Multi-Level VAE**: Bouchacourt et al. (2018) — Group-level vs instance-level latents.
- **Conditional generation with split latents**: Kingma et al. (2014) — M2 model (semi-supervised VAE with y and z).

## Appendix B: Quick-Start Checklist for Code Agent

```
[ ] Set up project structure (Section 8)
[ ] Implement GRL (Section 9.2) — this is a standalone function, test it
[ ] Implement Encoder with two heads (Section 2.2 or 2.3)
[ ] Implement Decoder
[ ] Implement Classifier MLP
[ ] Implement Adversary MLP (using GRL)
[ ] Implement DCVAE model class (Section 9.1) with z_c dropout
[ ] Implement individual losses (Section 3)
[ ] Implement CombinedLoss with phase scheduling (Section 9.3)
[ ] Implement Trainer with 3-phase schedule (Section 9.4)
[ ] Implement collapse detection metrics (Section 7.1)
[ ] Set up logging (wandb or tensorboard)
[ ] Run Experiment 1 (MNIST sanity check)
[ ] Check collapse alarms after Exp 1
[ ] Run Experiment 2 (ablation on FashionMNIST)
[ ] Implement Tier 2 backbone (Section 2.3)
[ ] Run Experiment 3 (CIFAR-10)
[ ] Implement visualization suite (Section 7.3)
[ ] Run Experiments 4-5 as needed
```
