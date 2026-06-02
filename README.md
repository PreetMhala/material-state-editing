# Physically Consistent Material-State Editing Using MARBLE-Style CLIP-Space Control and Frozen SDXL

> **CSE 523: Advanced Project 1** — Stony Brook University  
> **Author:** Prit Mhala · `pmhala@cs.stonybrook.edu`  
> **Supervised by:** Prof. Dimitris Samaras · **Mentor:** Alexandros Graikos

---

## Overview

This project addresses the problem of **physical-state editing**: given a clean photograph of a 3D object, generate the same object appearing *wet*, *rusty*, or *scratched* at a user-controlled intensity level — while keeping the original object's identity, geometry, material, and viewpoint intact.

Standard diffusion-based editing tools tend to **over-edit**: they apply the desired state but also unintentionally repaint the object's base color, change surface texture, or drift from the original geometry. This work adapts the [MARBLE](https://github.com/markwei/MARBLE) CLIP-space offset framework for the single-state physical editing task and introduces two improvements — a **regularized MLP** and a **denoise calibration sweep** — that together produce consistent improvements across all three states.

---

## Pipeline

```
Blender-Rendered Dataset          CLIP Embedding         MLP Training          SDXL img2img
  (Wet / Rust / Scratch)    →    Extraction (ViT-L/14)  →  f(e_clean, s) → Δ  →  + IP-Adapter  →  Edited Image
  12 objects × 4 views                                   (offset predictor)      denoise ∈ [0.55, 0.90]
  × 4 HDRIs × 6 intensities
```

The MLP learns to predict the CLIP-space offset that transforms a clean object embedding into the target-state embedding at a given intensity. At inference, this predicted offset is added to the clean image's CLIP embedding and passed through IP-Adapter to steer SDXL img2img generation.

![Pipeline](figures/fig_pipeline.png)

---

## Physical States

| State | What Changes | Blender Shader Approach |
|-------|-------------|------------------------|
| **Wet** | Surface roughness decreases, glossy BSDF overlay added, noise-driven wet patch coverage | Glossy BSDF mixed over original with Noise texture mask |
| **Rust** | Orange-brown corrosion on metallic/dark/recessed areas, bump normals | Multi-scale Noise + per-material bias (dark, metallic, AO) |
| **Scratch** | Thin directional bright marks, raised edges, increasing surface coverage | Anisotropic Noise → thresholded ramp + Voronoi cell break-up |

![Blender Shaders](figures/fig_blender_shaders.png)

---

## Dataset

The dataset was fully rendered in Blender 4 using Cycles (128 samples/px, GPU via CUDA, AgX tonemap at −0.8 EV). Three separate Python scripts produce paired clean-and-state images for each physical state.

| Split | Objects | Views | HDRIs | Intensities | Pairs / State |
|-------|---------|-------|-------|-------------|---------------|
| Train | 9 | 4 | 4 | 0.0, 0.2, 0.4, 0.6, 0.8, 1.0 | 720 |
| Test  | 3 | 4 | 4 | 0.2, 0.4, 0.6, 0.8, 1.0 | 240 |

**Total rendered images:** 3,456 across all three states.  
Images are saved as 1024×1024 RGBA PNGs.

---

## Method

### Baseline MARBLE-Style MLP

A small MLP `f_θ(e_clean, s) → Δ̂` is trained to predict the CLIP offset for a target state at intensity `s`. Training minimises:

```
L_base = MSE(Δ̂, Δ_gt) + 0.1 · L_cos
```

At inference, SDXL img2img runs with denoise strength = 1.0 (full freedom), which allows over-editing.

### Regularized MLP

Four additional loss terms are added to address the baseline's failure modes:

```
L_reg = L_base
      + λ_mag   · L_mag      (smooth-L1 on predicted vs GT offset norm)
      + λ_ratio · L_ratio    (ratio ||Δ̂|| / ||Δ_gt|| → 1.0)
      + λ_mono  · L_mono     (monotonically increasing norm across intensities)
      + λ_low   · L_low      (penalise over-prediction at s = 0.2)
```

Loss weights: `λ_cos = 0.25`, `λ_mag = 0.20`, `λ_ratio = 0.10`, `λ_mono = 0.05`, `λ_low = 0.15`.  
Optimizer: AdamW, lr = 7×10⁻⁴, weight decay 10⁻⁴, 250 epochs, cosine annealing to 10⁻⁵.

### Denoise Calibration

A sweep over denoise strength `d ∈ {0.55, 0.70, 0.80, 0.85, 0.90}` is run using the regularized MLP weights. The best value per state is chosen based on the full evaluation suite.

| State | Best Denoise | Rationale |
|-------|-------------|-----------|
| Wet   | **0.90** | Broad reflectance change needs more diffusion freedom |
| Rust  | **0.90** | Global corrosion pattern benefits from more freedom |
| Scratch | **0.80** | High-frequency local marks need less global repaint |

---

## Results

### CLIP-Space Control Metrics

| State | Method | Direction↑ | Ratio Error↓ | CLIP pred-GT↑ |
|-------|--------|-----------|-------------|--------------|
| Wet | Baseline | 0.3039 | 0.9073 | 0.8223 |
| Wet | **wet_reg_denoise_090** | **0.3287** | **0.8091** | **0.8415** |
| Rust | Baseline | 0.2539 | 22.888 | 0.8582 |
| Rust | **rust_reg_denoise_090** | **0.2656** | **20.144** | **0.8647** |
| Scratch | Baseline | 0.2498 | 2.1440 | 0.7996 |
| Scratch | **scratch_reg_denoise_080** | **0.3054** | **1.9163** | **0.8174** |

### Identity-Preservation Improvements (Best vs. Baseline)

| State | DINO c-p ↑ | LPIPS c-p ↓ | LAB Drift ↓ | RGB Drift ↓ |
|-------|-----------|------------|------------|------------|
| Wet | +0.0361 | +0.0221 | −12.48 | −0.0813 |
| Rust | +0.0135 | +0.0134 | −10.25 | −0.0651 |
| Scratch | +0.0225 | +0.0207 | **−17.40** | **−0.1078** |

### Visual Results

<table>
<tr>
<td align="center"><b>Wet</b></td>
<td align="center"><b>Rust</b></td>
<td align="center"><b>Scratch</b></td>
</tr>
<tr>
<td><img src="figures/fig_strip_wet.png" width="280"/></td>
<td><img src="figures/fig_strip_rust.png" width="280"/></td>
<td><img src="figures/fig_strip_scratch.png" width="280"/></td>
</tr>
</table>

**All-experiment comparison per state:**

| Wet | Rust | Scratch |
|-----|------|---------|
| ![](figures/fig_allexp_wet.png) | ![](figures/fig_allexp_rust.png) | ![](figures/fig_allexp_scratch.png) |

**Metric curves across experiments:**

| Wet | Rust | Scratch |
|-----|------|---------|
| ![](figures/fig_metrics_wet.png) | ![](figures/fig_metrics_rust.png) | ![](figures/fig_metrics_scratch.png) |

**Multi-view outputs (best method):**

| Wet | Rust | Scratch |
|-----|------|---------|
| ![](figures/fig_multiview_wet.png) | ![](figures/fig_multiview_rust.png) | ![](figures/fig_multiview_scratch.png) |

**Identity preservation across all three states:**

![Identity Metrics](figures/fig_identity_all_states.png)

**Summary bar chart:**

![Summary](figures/fig_summary_bar.png)

---

## Repository Structure

```
material-state-editing/
├── blender/                        # Blender rendering scripts (run with Blender's Python)
│   ├── render_wet_dataset.py       # Wet-state dataset renderer
│   ├── render_rust_dataset.py      # Rust-state dataset renderer
│   └── render_scratch_dataset.py   # Scratch-state dataset renderer
│
├── training/                       # MLP training scripts
│   ├── train_wet_baseline.py       # Wet baseline MLP (MSE + cos loss)
│   ├── train_wet_reg.py            # Wet regularized MLP
│   ├── train_rust_baseline.py      # Rust baseline MLP
│   ├── train_rust_reg.py           # Rust regularized MLP
│   ├── train_scratch_baseline.py   # Scratch baseline MLP
│   └── train_scratch_reg.py        # Scratch regularized MLP
│
├── inference/                      # Test / generation scripts
│   ├── test_wet_baseline.py
│   ├── test_wet_reg.py
│   ├── test_wet_reg_denoise_sweep.py
│   ├── test_rust_baseline.py
│   ├── test_rust_reg.py
│   ├── test_rust_reg_denoise_sweep.py
│   ├── test_scratch_baseline.py
│   ├── test_scratch_reg.py
│   └── test_scratch_reg_denoise_sweep.py
│
├── evaluation/                     # Metric computation scripts
│   ├── evaluate_wet_direction.py
│   ├── evaluate_wet_reg_denoise.py
│   ├── evaluate_rust_direction.py
│   ├── evaluate_rust_reg_denoise.py
│   ├── evaluate_scratch_direction.py
│   ├── evaluate_scratch_reg_denoise.py
│   ├── evaluate_identity_metrics_wet_rust.py
│   └── evaluate_identity_metrics_scratch.py
│
├── visualization/                  # Figure generation
│   ├── visualize_results.py
│   └── generate_report_figures.py
│
└── figures/                        # All report figures (PNG)
    ├── fig_pipeline.png
    ├── fig_blender_shaders.png
    ├── fig_strip_{wet,rust,scratch}.png
    ├── fig_allexp_{wet,rust,scratch}.png
    ├── fig_metrics_{wet,rust,scratch}.png
    ├── fig_multiview_{wet,rust,scratch}.png
    ├── fig_identity_all_states.png
    ├── fig_summary_bar.png
    └── fig_training_curves.png
```

---

## Dependencies

| Component | Requirement |
|-----------|-------------|
| Blender rendering | Blender 4.x (Cycles, CUDA GPU) |
| MLP training | PyTorch ≥ 2.0, Python 3.10+ |
| Inference | MARBLE pipeline, IP-Adapter, Diffusers, `rembg` |
| Evaluation | `timm` (DINO), `lpips`, `scikit-image`, `numpy` |
| Visualization | `matplotlib`, `seaborn`, `Pillow` |

The MARBLE pipeline (`marble.py`, `parametric_control_mlp.py`) and IP-Adapter weights are assumed to be installed at the server path configured in each script. Update the `sys.path` and model weight paths in the scripts before running.

---

## Evaluation Metrics

Three categories of metrics are computed on 240 held-out test pairs per state:

**CLIP-Space Control**
- **Direction Alignment ↑** — cosine similarity between predicted and GT CLIP offsets
- **CLIP pred-GT Similarity ↑** — cosine similarity between predicted and GT image embeddings
- **Delta Norm Ratio** — `‖Δ̂‖ / ‖Δ_gt‖`; ideal = 1.0
- **Ratio Error ↓** — `|ratio − 1|`

**Identity Preservation** (predicted vs. clean)
- **DINO clean-pred Similarity ↑** — structural identity preservation
- **LPIPS clean-pred Distance ↓** — perceptual distance from original
- **Masked LAB Color Drift ↓** — LAB color change over object mask
- **Masked RGB Drift ↓** — RGB distribution shift over object mask

**Target Faithfulness** (predicted vs. GT state image)
- **DINO pred-GT Similarity ↑**
- **LPIPS pred-GT Distance ↓**

---

## Key Findings

1. **Baseline over-edits.** MARBLE-style MLP with denoise = 1.0 produces visible state changes but also repaints the object's base color and texture.

2. **Regularized MLP improves direction and magnitude.** The additional loss terms encourage the predicted offset to point in the correct direction and have the correct norm, especially at low intensities.

3. **Denoise calibration is the most impactful improvement.** Reducing the SDXL img2img denoise strength from 1.0 to a state-specific value consistently improves all metric categories simultaneously.

4. **State-specific denoise values matter.** Wet and rust benefit from denoise = 0.90 (global appearance changes need more freedom); scratch benefits from denoise = 0.80 (local high-frequency marks need less global repaint).

5. **Best methods improve direction alignment by up to 22%, reduce ratio error by up to 12%, and reduce LAB color drift by up to 47%** compared to the baseline.

---

## Limitations and Future Work

**Current limitations:**
- Dataset limited to 12 synthetic Blender objects; no real-image generalization tested yet
- Denoise values selected from test observations (should use a validation split)
- Low-intensity rust remains challenging due to very small GT CLIP deltas
- CLIP global descriptors cannot fully capture local high-frequency scratch quality

**Planned next steps:**
- Zero-shot compositional state editing (rust+wet, scratch+wet, rust+scratch)
- Adaptive denoise predictor: `d = g(state, intensity, e_clean)`
- Scale to 50 objects with proper train/val/test splits
- Comparison against SDXL img2img prompt baseline, InstructPix2Pix, and FLUX Kontext
- Per-block IP-Adapter routing for state-specific spatial control

---

## Citation

If you use this work, please cite:

```bibtex
@misc{mhala2025materialstate,
  title     = {Physically Consistent Material-State Editing Using MARBLE-Style CLIP-Space Control and Frozen SDXL},
  author    = {Prit Mhala},
  year      = {2025},
  note      = {CSE 523: Advanced Project 1, Stony Brook University},
  supervisor = {Dimitris Samaras},
  mentor    = {Alexandros Graikos}
}
```

---

## Acknowledgements

This project builds on the [MARBLE](https://arxiv.org/abs/2312.01003) framework for CLIP-space material control. The SDXL img2img pipeline and IP-Adapter integration use the [Diffusers](https://github.com/huggingface/diffusers) library. Background removal for test images uses [rembg](https://github.com/danielgatis/rembg). Identity metrics use DINO features via [timm](https://github.com/huggingface/pytorch-image-models).
