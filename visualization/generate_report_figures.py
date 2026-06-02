"""
Generate all figures for the project report.
Saves PNGs to report_figures/
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from PIL import Image

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
OUT  = BASE / "report_figures"
OUT.mkdir(exist_ok=True)

WET_RUST = BASE / "wet_rust_from_bigflow"
SCRATCH  = BASE / "scratch_from_bigcone"

# ── helpers ──────────────────────────────────────────────────────────────────

def load_img(path):
    if path and Path(path).exists():
        return np.array(Image.open(path).convert("RGB"))
    return None

def find_img(base, folder, obj, view, hdri, fname):
    p = base / folder / obj / view / hdri / fname
    if p.exists(): return p
    p2 = base / folder / obj / view / fname
    if p2.exists(): return p2
    return None

def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  saved: {name}")

# ── fig 1: pipeline diagram ──────────────────────────────────────────────────

def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 3.5))
    fig.patch.set_facecolor("white")
    ax.set_axis_off()
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4)

    boxes = [
        (0.3, 1.5, "Blender\nRendered\nDataset\n(Wet/Rust/Scratch)", "#cfe2ff"),
        (2.5, 1.5, "CLIP\nEmbedding\nExtraction\n(ViT-L/14)", "#d4edda"),
        (4.7, 1.5, "MLP Training\n(offset predictor)\n$f(e_{clean}, s)\\to\\Delta$", "#fff3cd"),
        (6.9, 1.5, "SDXL\nImg2Img\n+ IP-Adapter\n(frozen)", "#f8d7da"),
        (9.1, 1.5, "Edited\nOutput\nImage", "#e2d9f3"),
    ]

    for (x, y, label, color) in boxes:
        rect = FancyBboxPatch((x, y - 0.9), 1.9, 1.8,
                                   boxstyle="round,pad=0.07",
                                   facecolor=color, edgecolor="#444", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + 0.95, y, label, ha="center", va="center",
                fontsize=8.5, fontweight="bold")

    for i in range(len(boxes) - 1):
        x = boxes[i][0] + 1.9
        ax.annotate("", xy=(boxes[i+1][0], 1.5), xytext=(x, 1.5),
                    arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))

    ax.text(5.5, 3.7, "Material-State Editing Pipeline",
            ha="center", va="center", fontsize=13, fontweight="bold")

    # Denoise annotation
    ax.annotate("denoise\nstrength ∈\n{0.55..0.90}",
                xy=(7.85, 0.65), xytext=(7.85, 0.1),
                ha="center", fontsize=7.5, color="#a00",
                arrowprops=dict(arrowstyle="->", color="#a00", lw=1))

    save(fig, "fig_pipeline.png")


# ── fig 2: blender shaders diagram ───────────────────────────────────────────

def fig_blender_shaders():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    fig.patch.set_facecolor("white")
    fig.suptitle("Blender Shader Overlay Nodes per Physical State",
                 fontsize=12, fontweight="bold", y=1.02)

    configs = [
        ("WET", "#1f77b4", [
            ("TexCoord\n+ Noise", "#d0e4ff"),
            ("ValToRGB\n(ramp)", "#b3d4ff"),
            ("Math×\n(intensity)", "#8ec5ff"),
            ("Glossy BSDF\n(roughness↓)", "#5e9be0"),
            ("MixShader", "#cfe2ff"),
        ], "Original BSDF → Mix → Output\nRoughness multiplier on texture"),
        ("RUST", "#d62728", [
            ("TexCoord\n+ Mapping", "#ffd5d5"),
            ("3× Noise\n(broad/med/fine)", "#ffb3b3"),
            ("Bias Nodes\n(dark/metal/AO)", "#ff8888"),
            ("Rust BSDF\n(orange-brown)", "#e05555"),
            ("BumpNode\n+ MixShader", "#ffd5d5"),
        ], "Multi-scale noise mask × material bias\nBump for surface roughness"),
        ("SCRATCH", "#ff7f0e", [
            ("TexCoord\n+ Mapping\n(stretched XZ)", "#ffe6cc"),
            ("Noise\n(directional\nstreak)", "#ffc88a"),
            ("CONSTANT\nramp thresh.", "#ffaa55"),
            ("Voronoi\n(cell break)", "#ff8c00"),
            ("Bright BSDF\n+ Bump\n+ MixShader", "#ffe6cc"),
        ], "Anisotropic noise × Voronoi pattern\nConstant-ramp threshold → sharp marks"),
    ]

    for ax, (title, color, nodes, note) in zip(axes, configs):
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=11, fontweight="bold", color=color, pad=6)

        n = len(nodes)
        for i, (label, fc) in enumerate(nodes):
            y = 0.82 - i * 0.155
            rect = FancyBboxPatch((0.08, y - 0.055), 0.84, 0.11,
                                       boxstyle="round,pad=0.02",
                                       facecolor=fc, edgecolor=color,
                                       linewidth=1.0,
                                       transform=ax.transAxes)
            ax.add_patch(rect)
            ax.text(0.5, y, label, ha="center", va="center",
                    fontsize=7.5, transform=ax.transAxes)
            if i < n - 1:
                ax.annotate("", xy=(0.5, y - 0.055),
                            xytext=(0.5, y - 0.055 + 0.01),
                            xycoords="axes fraction", textcoords="axes fraction",
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0))

        ax.text(0.5, 0.04, note, ha="center", va="bottom",
                fontsize=6.8, color="#555", transform=ax.transAxes,
                linespacing=1.4)

    plt.tight_layout()
    save(fig, "fig_blender_shaders.png")


# ── fig 3: metrics comparison for all 3 states ───────────────────────────────

def load_comparison_csv(state):
    paths = {
        "wet":     WET_RUST / "train_wet_reg_denoise_refine" / "wet_denoise_refined_methods_comparison.csv",
        "rust":    WET_RUST / "train_rust_reg_denoise"       / "rust_denoise_methods_comparison.csv",
        "scratch": SCRATCH  / "train_scratch_reg_denoise"    / "scratch_denoise_methods_comparison.csv",
    }
    p = paths[state]
    return pd.read_csv(p) if p.exists() else None


METHOD_ORDER = {
    "wet":     ["baseline", "wet_reg", "wet_reg_denoise_055",
                "wet_reg_denoise_070", "wet_reg_denoise_085", "wet_reg_denoise_090",
                "wet_reg_scaled_075"],
    "rust":    ["baseline", "rust_reg", "rust_reg_denoise_070",
                "rust_reg_denoise_080", "rust_reg_denoise_085", "rust_reg_denoise_090"],
    "scratch": ["baseline", "scratch_reg", "scratch_reg_denoise_070",
                "scratch_reg_denoise_080", "scratch_reg_denoise_085", "scratch_reg_denoise_090"],
}

BEST = {"wet": "wet_reg_denoise_090",
        "rust": "rust_reg_denoise_090",
        "scratch": "scratch_reg_denoise_080"}

PALETTE = ["#888888","#aec7e8","#1f77b4","#0d4f8a","#9467bd","#2ca02c","#98df8a","#ff7f0e"]


def fig_metrics_per_state(state):
    df = load_comparison_csv(state)
    if df is None: return

    methods = METHOD_ORDER.get(state, df["method"].unique().tolist())
    color_map = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(methods)}
    best = BEST[state]

    metrics = [
        ("direction_alignment_mean", "Direction Alignment ↑"),
        ("ratio_error_mean",         "Ratio Error ↓"),
        ("clip_pred_vs_gt_mean",     "CLIP pred–GT ↑"),
    ]

    state_colors = {"wet": "#1f77b4", "rust": "#d62728", "scratch": "#ff7f0e"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.patch.set_facecolor("white")
    fig.suptitle(f"{state.upper()} — Metric Progression Across Experiments",
                 fontsize=12, fontweight="bold", color=state_colors[state])

    for ax, (col, ylabel) in zip(axes, metrics):
        for method in methods:
            sub = df[df["method"] == method].sort_values("intensity")
            if col not in sub.columns or sub.empty: continue
            lw = 2.5 if method == best else 1.3
            ls = "-"
            label = method.replace("_", " ")
            ax.plot(sub["intensity"], sub[col], marker="o", markersize=4,
                    linewidth=lw, linestyle=ls, color=color_map[method], label=label)
        if col == "ratio_error_mean":
            ax.axhline(0, color="green", linestyle=":", lw=1.2, alpha=0.6, label="ideal=0")
        ax.set_title(ylabel, fontsize=9, fontweight="bold")
        ax.set_xlabel("Intensity", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        ax.spines[["top","right"]].set_visible(False)

    handles = [plt.Line2D([0],[0], color=color_map[m], lw=2, marker="o", markersize=4,
                           label=m.replace("_"," ") + (" ★" if m == best else ""))
               for m in methods if m in color_map]
    axes[-1].legend(handles=handles, loc="upper right", fontsize=6.5, frameon=True,
                    title="Methods", title_fontsize=7)

    plt.tight_layout()
    save(fig, f"fig_metrics_{state}.png")


# ── fig 4: identity metrics all states ───────────────────────────────────────

def fig_identity_all_states():
    id_paths = {
        "wet":     WET_RUST / "identity_metrics" / "identity_metrics_wet_rust_summary.csv",
        "rust":    WET_RUST / "identity_metrics" / "identity_metrics_wet_rust_summary.csv",
        "scratch": SCRATCH  / "identity_metrics_scratch" / "identity_metrics_scratch_summary.csv",
    }

    state_colors = {"wet": "#1f77b4", "rust": "#d62728", "scratch": "#ff7f0e"}

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.patch.set_facecolor("white")
    fig.suptitle("Identity Preservation Metrics — Baseline vs Best Method",
                 fontsize=13, fontweight="bold")

    for col_i, state in enumerate(["wet", "rust", "scratch"]):
        df_full = pd.read_csv(id_paths[state]) if id_paths[state].exists() else None
        if df_full is None: continue
        df = df_full[df_full["task"] == state].copy() if "task" in df_full.columns else df_full
        methods = df["method"].unique()
        color = state_colors[state]

        for row_i, (metric, title) in enumerate([
            ("dino_clean_pred_mean", "DINO Identity ↑"),
            ("lpips_clean_pred_mean", "LPIPS ↓"),
        ]):
            ax = axes[row_i, col_i]
            ax.set_facecolor("white")
            ax.spines[["top","right"]].set_visible(False)
            if metric not in df.columns: continue
            for m in methods:
                sub = df[df["method"] == m].sort_values("intensity")
                if sub.empty: continue
                best_m = BEST[state]
                lw = 2.5 if m == best_m or (state == "wet" and "wet" in m and "090" in m) \
                     else 1.3
                ax.plot(sub["intensity"], sub[metric], marker="o", markersize=3,
                        linewidth=lw, label=m.replace("_", " "))
            if col_i == 0:
                ax.set_ylabel(title, fontsize=8)
            ax.set_title(f"{state.upper()} — {title}", fontsize=8.5, fontweight="bold",
                         color=color)
            ax.set_xlabel("Intensity", fontsize=7.5)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=5.5, frameon=True)

    plt.tight_layout()
    save(fig, "fig_identity_all_states.png")


# ── fig 5: image strips per state (baseline vs best) ─────────────────────────

def fig_image_strip(state, base_dir, exps, obj, view, hdri):
    """
    2 rows: baseline (top) and best (bottom).
    Cols: reference | intensity 0.2 | 0.4 | 0.6 | 0.8 | 1.0
    """
    INTENSITIES = [0.2, 0.4, 0.6, 0.8, 1.0]
    state_colors = {"wet": "#1f77b4", "rust": "#d62728", "scratch": "#ff7f0e"}

    baseline_label, baseline_folder, baseline_prefix = exps[0]
    best_label, best_folder, best_prefix = next(
        (e for e in exps if "★" in e[0]), exps[-1])

    n_cols = 1 + len(INTENSITIES)
    fig, axes = plt.subplots(3, n_cols, figsize=(14, 6.5))
    fig.patch.set_facecolor("white")
    fig.suptitle(f"{state.upper()} — Reference  /  GT  /  Baseline  /  Best Method\n"
                 f"({obj[:20]}  ·  {view}  ·  {hdri[:22]})",
                 fontsize=10, fontweight="bold", color=state_colors[state])

    ref_img = load_img(find_img(base_dir, best_folder, obj, view, hdri, "reference_clean.png"))

    row_labels = ["Ground Truth", f"Baseline\n({baseline_prefix[:20]})",
                  f"Best\n({best_prefix[:22]})"]
    row_prefixes = [
        ("gt", "gt_intensity"),
        ("baseline", baseline_prefix),
        ("best", best_prefix),
    ]

    for row_i, (row_key, prefix) in enumerate(row_prefixes):
        # reference col
        ax0 = axes[row_i, 0]
        ax0.set_axis_off()
        if ref_img is not None:
            ax0.imshow(ref_img)
        if row_i == 0:
            ax0.set_title("Reference\n(Clean)", fontsize=7.5, fontweight="bold")
        ax0.set_ylabel(row_labels[row_i], fontsize=7.5, rotation=0,
                       labelpad=60, va="center")

        for col_i, inten in enumerate(INTENSITIES):
            ax = axes[row_i, col_i + 1]
            ax.set_axis_off()

            if row_key == "gt":
                fname = f"gt_intensity_{inten:.1f}.png"
                folder = best_folder
            else:
                fname = f"{prefix}_{inten:.1f}.png"
                folder = baseline_folder if row_key == "baseline" else best_folder

            img = load_img(find_img(base_dir, folder, obj, view, hdri, fname))
            if img is not None:
                ax.imshow(img)
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(1.5 if row_key == "best" else 0.5)
                    sp.set_color("#2ca02c" if row_key == "best" else "#ccc")
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        fontsize=7, color="#aaa", transform=ax.transAxes)

            if row_i == 0:
                ax.set_title(f"Int. {inten:.1f}", fontsize=7.5)

    plt.tight_layout()
    save(fig, f"fig_strip_{state}.png")


# ── fig 6: all-experiment image grid per state ───────────────────────────────

def fig_all_experiments_grid(state, base_dir, exps, obj, view, hdri):
    SHOW = [0.2, 0.6, 1.0]
    state_colors = {"wet": "#1f77b4", "rust": "#d62728", "scratch": "#ff7f0e"}

    n_exp  = len(exps)
    n_cols = 1 + len(SHOW) * 2  # ref + 3 GT + 3 pred

    fig = plt.figure(figsize=(14, 2.8 * n_exp + 1.2))
    fig.patch.set_facecolor("white")
    fig.suptitle(f"{state.upper()} — All Experiments  ·  {obj[:18]}  ·  {view}  ·  {hdri[:20]}",
                 fontsize=10, fontweight="bold", color=state_colors[state], y=0.99)

    gs = gridspec.GridSpec(n_exp + 1, n_cols, figure=fig,
                           hspace=0.08, wspace=0.04,
                           top=0.94, bottom=0.02, left=0.14, right=0.99)

    col_hdr = ["Ref (Clean)"] + [f"GT {i:.1f}" for i in SHOW] + [f"Pred {i:.1f}" for i in SHOW]
    col_colors = ["#ffe6cc"] + ["#dae8fc"]*3 + ["#d5e8d4"]*3

    for c, (hdr, bg) in enumerate(zip(col_hdr, col_colors)):
        ax = fig.add_subplot(gs[0, c])
        ax.set_axis_off()
        from matplotlib.patches import FancyBboxPatch
        ax.add_patch(FancyBboxPatch((0.02, 0.1), 0.96, 0.8, boxstyle="round,pad=0.02",
                                    facecolor=bg, transform=ax.transAxes))
        ax.text(0.5, 0.5, hdr, ha="center", va="center",
                fontsize=7, fontweight="bold", transform=ax.transAxes)

    for r, (label, folder, prefix) in enumerate(exps):
        for c in range(n_cols):
            ax = fig.add_subplot(gs[r + 1, c])
            ax.set_axis_off()

            if c == 0:
                img = load_img(find_img(base_dir, folder, obj, view, hdri, "reference_clean.png"))
                if img is not None: ax.imshow(img)
                ax.set_ylabel(label, fontsize=6.8, rotation=0,
                              labelpad=5, ha="right", va="center",
                              fontweight="bold" if "★" in label else "normal",
                              color=state_colors[state] if "★" in label else "#333")
                ax.yaxis.set_label_position("left")
                ax.set_yticks([])
                ax.set_xticks([])
                ax.set_axis_on()
                ax.spines[:].set_visible(False)
                continue

            if c <= len(SHOW):
                inten = SHOW[c-1]
                fname = f"gt_intensity_{inten:.1f}.png"
                img = load_img(find_img(base_dir, folder, obj, view, hdri, fname))
            else:
                inten = SHOW[c - len(SHOW) - 1]
                fname = f"{prefix}_{inten:.1f}.png"
                img = load_img(find_img(base_dir, folder, obj, view, hdri, fname))

            if img is not None:
                ax.imshow(img)
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color("#2ca02c" if "★" in label and c > len(SHOW) else "#ddd")
                    sp.set_linewidth(1.5 if "★" in label else 0.4)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        fontsize=6, color="#aaa", transform=ax.transAxes)

    plt.tight_layout()
    save(fig, f"fig_allexp_{state}.png")


# ── fig 7: multiview best method ─────────────────────────────────────────────

def fig_multiview(state, base_dir, exps, obj, hdri):
    best_label, best_folder, best_prefix = next(
        (e for e in exps if "★" in e[0]), exps[-1])
    state_colors = {"wet": "#1f77b4", "rust": "#d62728", "scratch": "#ff7f0e"}
    SHOW = [0.2, 0.6, 1.0]
    views = [f"view_{i}" for i in range(4)]

    n_cols = 1 + len(SHOW) * 2
    fig = plt.figure(figsize=(14, 10))
    fig.patch.set_facecolor("white")
    fig.suptitle(f"{state.upper()} Best Method ({best_prefix[:25]}) — 4 Views\n"
                 f"{obj[:20]}  ·  {hdri[:22]}",
                 fontsize=10, fontweight="bold", color=state_colors[state], y=0.99)

    gs = gridspec.GridSpec(5, n_cols, figure=fig,
                           hspace=0.06, wspace=0.04,
                           top=0.94, bottom=0.02, left=0.08, right=0.99)

    col_hdr = ["Reference"] + [f"GT {i:.1f}" for i in SHOW] + [f"Pred {i:.1f}" for i in SHOW]
    col_bgs  = ["#ffe6cc"] + ["#dae8fc"]*3 + ["#d5e8d4"]*3

    for c, (h, bg) in enumerate(zip(col_hdr, col_bgs)):
        ax = fig.add_subplot(gs[0, c])
        ax.set_axis_off()
        from matplotlib.patches import FancyBboxPatch
        ax.add_patch(FancyBboxPatch((0.02, 0.1), 0.96, 0.8, boxstyle="round,pad=0.02",
                                    facecolor=bg, transform=ax.transAxes))
        ax.text(0.5, 0.5, h, ha="center", va="center",
                fontsize=7.5, fontweight="bold", transform=ax.transAxes)

    for r, view in enumerate(views):
        for c in range(n_cols):
            ax = fig.add_subplot(gs[r + 1, c])
            ax.set_axis_off()
            if c == 0:
                img = load_img(find_img(base_dir, best_folder, obj, view, hdri, "reference_clean.png"))
                if img is not None: ax.imshow(img)
                ax.set_ylabel(view, fontsize=8, rotation=0,
                              labelpad=5, ha="right", va="center", fontweight="bold")
                ax.yaxis.set_label_position("left")
                ax.set_yticks([])
                ax.set_xticks([])
                ax.set_axis_on()
                ax.spines[:].set_visible(False)
                continue
            if c <= len(SHOW):
                inten = SHOW[c-1]
                fname = f"gt_intensity_{inten:.1f}.png"
            else:
                inten = SHOW[c - len(SHOW) - 1]
                fname = f"{best_prefix}_{inten:.1f}.png"
            img = load_img(find_img(base_dir, best_folder, obj, view, hdri, fname))
            if img is not None: ax.imshow(img)

    plt.tight_layout()
    save(fig, f"fig_multiview_{state}.png")


# ── fig 8: unified summary bar chart ─────────────────────────────────────────

def fig_summary_bar():
    data = {
        "Wet\n(denoise=0.90)":     [8.17, 10.83, 2.34, 5.04, 35.95, 2.25],
        "Rust\n(denoise=0.90)":    [4.62,  11.99, 0.75, 1.68, 26.85, 2.07],
        "Scratch\n(denoise=0.80)": [22.25, 10.62, 2.23, 3.51, 54.11, 3.33],
    }
    metrics = ["Dir. Align.\n(%)", "Ratio Err.\nReduction\n(%)",
               "CLIP pred-GT\n(%)", "DINO\nIdentity\n(+%)",
               "LAB Drift\nReduction", "LPIPS\nReduction\n(%)"]
    colors = ["#1f77b4", "#d62728", "#ff7f0e"]

    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4.5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Relative Improvement of Best Method over Baseline — All States",
                 fontsize=12, fontweight="bold")

    for ax, metric, m_i in zip(axes, metrics, range(len(metrics))):
        vals = [data[k][m_i] for k in data]
        bars = ax.bar(range(len(data)), vals, color=colors, edgecolor="white",
                      linewidth=0.5, width=0.55)
        ax.set_xticks(range(len(data)))
        ax.set_xticklabels(list(data.keys()), fontsize=7.5, ha="center")
        ax.set_title(metric, fontsize=8.5, fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    save(fig, "fig_summary_bar.png")


# ── fig 9: training curve from logs ──────────────────────────────────────────

def parse_log(log_path):
    epochs, losses = [], []
    if not Path(log_path).exists():
        return epochs, losses
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if "epoch" in line.lower() and "loss" in line.lower():
                parts = line.replace(",","").split()
                ep_idx = next((i for i, p in enumerate(parts)
                               if "epoch" in p.lower()), None)
                ls_idx = next((i for i, p in enumerate(parts)
                               if "loss" in p.lower()), None)
                try:
                    if ep_idx is not None and ls_idx is not None:
                        ep = int(parts[ep_idx + 1].rstrip(":"))
                        ls = float(parts[ls_idx + 1])
                        epochs.append(ep)
                        losses.append(ls)
                except (ValueError, IndexError):
                    continue
    return epochs, losses


def fig_training_curves():
    logs = [
        ("Wet Baseline",    WET_RUST / "train_wet_fixed"   / "training_log.txt",    "#1f77b4", "-"),
        ("Wet Reg",         WET_RUST / "train_wet_reg"     / "training_log.txt",    "#1f77b4", "--"),
        ("Rust Baseline",   WET_RUST / "train_rust"        / "training_log.txt",    "#d62728", "-"),
        ("Rust Reg",        WET_RUST / "train_rust_reg"    / "training_log.txt",    "#d62728", "--"),
        ("Scratch Baseline",SCRATCH  / "train_scratch"     / "training_log.txt",    "#ff7f0e", "-"),
        ("Scratch Reg",     SCRATCH  / "train_scratch_reg" / "training_log.txt",    "#ff7f0e", "--"),
    ]

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor("white")
    plotted = 0
    for label, log_path, color, ls in logs:
        eps, losses = parse_log(log_path)
        if eps:
            ax.plot(eps, losses, label=label, color=color, linestyle=ls, linewidth=1.6)
            plotted += 1

    if plotted == 0:
        ax.text(0.5, 0.5, "Training logs not found or no parseable data.\n"
                "(Run training scripts to generate logs.)",
                ha="center", va="center", fontsize=10, color="#888",
                transform=ax.transAxes)
    else:
        ax.legend(fontsize=8, frameon=True)
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel("Loss", fontsize=9)

    ax.set_title("MLP Training Loss Curves", fontsize=11, fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save(fig, "fig_training_curves.png")


# ── main ─────────────────────────────────────────────────────────────────────

WET_EXPERIMENTS = [
    ("Baseline",           "test_wet_output_all_views_fixed",           "predicted_wet"),
    ("+ Reg MLP",          "test_wet_reg_output_all_views",             "predicted_wet_reg"),
    ("+ Denoise 0.55",     "test_wet_reg_denoise_0.55_output_all_views","predicted_wet_reg_denoise_0.55"),
    ("+ Denoise 0.70",     "test_wet_reg_denoise_0.70_output_all_views","predicted_wet_reg_denoise_0.70"),
    ("+ Denoise 0.80",     "test_wet_reg_denoise_0.80_output_all_views","predicted_wet_reg_denoise_0.80"),
    ("+ Denoise 0.85",     "test_wet_reg_denoise_0.85_output_all_views","predicted_wet_reg_denoise_0.85"),
    ("+ Denoise 0.90 ★",   "test_wet_reg_denoise_0.90_output_all_views","predicted_wet_reg_denoise_0.90"),
]

RUST_EXPERIMENTS = [
    ("Baseline",           "test_rust_output_all_views",                "predicted_rust"),
    ("+ Reg MLP",          "test_rust_reg_output_all_views",            "predicted_rust_reg"),
    ("+ Denoise 0.70",     "test_rust_reg_denoise_0.70_output_all_views","predicted_rust_reg_denoise_0.70"),
    ("+ Denoise 0.80",     "test_rust_reg_denoise_0.80_output_all_views","predicted_rust_reg_denoise_0.80"),
    ("+ Denoise 0.85",     "test_rust_reg_denoise_0.85_output_all_views","predicted_rust_reg_denoise_0.85"),
    ("+ Denoise 0.90 ★",   "test_rust_reg_denoise_0.90_output_all_views","predicted_rust_reg_denoise_0.90"),
]

SCRATCH_EXPERIMENTS = [
    ("Baseline",           "test_scratch_output_all_views",              "predicted_scratch"),
    ("+ Reg MLP",          "test_scratch_reg_output_all_views",          "predicted_scratch_reg"),
    ("+ Denoise 0.70",     "test_scratch_reg_denoise_0.70_output_all_views","predicted_scratch_reg_denoise_0.70"),
    ("+ Denoise 0.80 ★",   "test_scratch_reg_denoise_0.80_output_all_views","predicted_scratch_reg_denoise_0.80"),
    ("+ Denoise 0.85",     "test_scratch_reg_denoise_0.85_output_all_views","predicted_scratch_reg_denoise_0.85"),
    ("+ Denoise 0.90",     "test_scratch_reg_denoise_0.90_output_all_views","predicted_scratch_reg_denoise_0.90"),
]

OBJ  = "037_Jarra_Chuquibamba"
VIEW = "view_0"
HDRI = "ferndale_studio_01_4k"

def main():
    print("Generating report figures …\n")

    print("→ Fig 1: Pipeline diagram")
    fig_pipeline()

    print("→ Fig 2: Blender shader diagrams")
    fig_blender_shaders()

    print("→ Fig 3: Metrics wet")
    fig_metrics_per_state("wet")
    print("→ Fig 3: Metrics rust")
    fig_metrics_per_state("rust")
    print("→ Fig 3: Metrics scratch")
    fig_metrics_per_state("scratch")

    print("→ Fig 4: Identity metrics")
    fig_identity_all_states()

    print("→ Fig 5: Image strips (baseline vs best)")
    fig_image_strip("wet",     WET_RUST, WET_EXPERIMENTS,     OBJ, VIEW, HDRI)
    fig_image_strip("rust",    WET_RUST, RUST_EXPERIMENTS,    OBJ, VIEW, HDRI)
    fig_image_strip("scratch", SCRATCH,  SCRATCH_EXPERIMENTS, OBJ, VIEW, HDRI)

    print("→ Fig 6: All-experiments grids")
    fig_all_experiments_grid("wet",     WET_RUST, WET_EXPERIMENTS,     OBJ, VIEW, HDRI)
    fig_all_experiments_grid("rust",    WET_RUST, RUST_EXPERIMENTS,    OBJ, VIEW, HDRI)
    fig_all_experiments_grid("scratch", SCRATCH,  SCRATCH_EXPERIMENTS, OBJ, VIEW, HDRI)

    print("→ Fig 7: Multi-view best method")
    fig_multiview("wet",     WET_RUST, WET_EXPERIMENTS,     OBJ, HDRI)
    fig_multiview("rust",    WET_RUST, RUST_EXPERIMENTS,    OBJ, HDRI)
    fig_multiview("scratch", SCRATCH,  SCRATCH_EXPERIMENTS, OBJ, HDRI)

    print("→ Fig 8: Summary bar chart")
    fig_summary_bar()

    print("→ Fig 9: Training curves")
    fig_training_curves()

    print(f"\n✓ All figures saved to: {OUT}")
    print("Files generated:")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name}")

if __name__ == "__main__":
    main()
