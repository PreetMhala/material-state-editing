"""
Material State Editing — Results Visualizer
============================================
Generates a multi-page PDF report suitable for mentor presentation.

Usage:
    python visualize_results.py                    # Full report → report.pdf
    python visualize_results.py --state wet        # Only wet pages
    python visualize_results.py --out my_report.pdf
    python visualize_results.py --object 037_Jarra_Chuquibamba --view view_1

Requirements:
    pip install matplotlib pillow pandas numpy
"""

import os
import sys
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from PIL import Image

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────

BASE = Path(__file__).parent
WET_RUST = BASE / "wet_rust_from_bigflow"
SCRATCH   = BASE / "scratch_from_bigcone"

# ─── Experiment Registry ──────────────────────────────────────────────────────
# Each entry: label shown in plots, output folder name, predicted image prefix

WET_EXPERIMENTS = [
    ("Baseline",             "test_wet_output_all_views_fixed",          "predicted_wet"),
    ("+ Reg MLP",            "test_wet_reg_output_all_views",             "predicted_wet_reg"),
    ("+ Denoise 0.55",       "test_wet_reg_denoise_0.55_output_all_views","predicted_wet_reg_denoise_0.55"),
    ("+ Denoise 0.70",       "test_wet_reg_denoise_0.70_output_all_views","predicted_wet_reg_denoise_0.70"),
    ("+ Denoise 0.80",       "test_wet_reg_denoise_0.80_output_all_views","predicted_wet_reg_denoise_0.80"),
    ("+ Denoise 0.85",       "test_wet_reg_denoise_0.85_output_all_views","predicted_wet_reg_denoise_0.85"),
    ("+ Denoise 0.90 ★",     "test_wet_reg_denoise_0.90_output_all_views","predicted_wet_reg_denoise_0.90"),
]

RUST_EXPERIMENTS = [
    ("Baseline",             "test_rust_output_all_views",                "predicted_rust"),
    ("+ Reg MLP",            "test_rust_reg_output_all_views",            "predicted_rust_reg"),
    ("+ Denoise 0.70",       "test_rust_reg_denoise_0.70_output_all_views","predicted_rust_reg_denoise_0.70"),
    ("+ Denoise 0.80",       "test_rust_reg_denoise_0.80_output_all_views","predicted_rust_reg_denoise_0.80"),
    ("+ Denoise 0.85",       "test_rust_reg_denoise_0.85_output_all_views","predicted_rust_reg_denoise_0.85"),
    ("+ Denoise 0.90 ★",     "test_rust_reg_denoise_0.90_output_all_views","predicted_rust_reg_denoise_0.90"),
]

SCRATCH_EXPERIMENTS = [
    ("Baseline",             "test_scratch_output_all_views",             "predicted_scratch"),
    ("+ Reg MLP",            "test_scratch_reg_output_all_views",         "predicted_scratch_reg"),
    ("+ Denoise 0.70",       "test_scratch_reg_denoise_0.70_output_all_views","predicted_scratch_reg_denoise_0.70"),
    ("+ Denoise 0.80 ★",     "test_scratch_reg_denoise_0.80_output_all_views","predicted_scratch_reg_denoise_0.80"),
    ("+ Denoise 0.85",       "test_scratch_reg_denoise_0.85_output_all_views","predicted_scratch_reg_denoise_0.85"),
    ("+ Denoise 0.90",       "test_scratch_reg_denoise_0.90_output_all_views","predicted_scratch_reg_denoise_0.90"),
]

STATE_CONFIG = {
    "wet": {
        "experiments": WET_EXPERIMENTS,
        "base_dir": WET_RUST,
        "metrics_csv": WET_RUST / "train_wet_reg_denoise_refine" / "wet_denoise_refined_methods_comparison.csv",
        "identity_csv": WET_RUST / "identity_metrics" / "identity_metrics_wet_rust_summary.csv",
        "color": "#1f77b4",
        "emoji": "💧",
        "title": "WET State Editing",
        "best_method_csv": "wet_reg_denoise_090",
        "best_label": "Wet Reg + Denoise 0.90",
    },
    "rust": {
        "experiments": RUST_EXPERIMENTS,
        "base_dir": WET_RUST,
        "metrics_csv": WET_RUST / "train_rust_reg_denoise" / "rust_denoise_methods_comparison.csv",
        "identity_csv": WET_RUST / "identity_metrics" / "identity_metrics_wet_rust_summary.csv",
        "color": "#d62728",
        "emoji": "🔴",
        "title": "RUST State Editing",
        "best_method_csv": "rust_reg_denoise_090",
        "best_label": "Rust Reg + Denoise 0.90",
    },
    "scratch": {
        "experiments": SCRATCH_EXPERIMENTS,
        "base_dir": SCRATCH,
        "metrics_csv": SCRATCH / "train_scratch_reg_denoise" / "scratch_denoise_methods_comparison.csv",
        "identity_csv": SCRATCH / "identity_metrics_scratch" / "identity_metrics_scratch_summary.csv",
        "color": "#ff7f0e",
        "emoji": "✏️",
        "title": "SCRATCH State Editing",
        "best_method_csv": "scratch_reg_denoise_080",
        "best_label": "Scratch Reg + Denoise 0.80",
    },
}

INTENSITIES = [0.2, 0.4, 0.6, 0.8, 1.0]
SHOW_INTENSITIES = [0.2, 0.6, 1.0]   # subset shown in image grids

TEST_OBJECTS = ["037_Jarra_Chuquibamba",
                "02d9cd99adae48ba9119adbf01003b97",
                "33e7becc10f748999a2bff85aee1ed7a"]

HDRIS = ["ferndale_studio_01_4k", "ferndale_studio_08_4k",
         "qwantani_dusk_2_puresky_4k", "qwantani_noon_puresky_4k"]

HDRI_SHORT = {
    "ferndale_studio_01_4k":       "Studio 01",
    "ferndale_studio_08_4k":       "Studio 08",
    "qwantani_dusk_2_puresky_4k":  "Qwantani Dusk",
    "qwantani_noon_puresky_4k":    "Qwantani Noon",
}

# ─── Style ────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 120,
})

STATE_COLORS = {
    "wet":     "#1f77b4",
    "rust":    "#d62728",
    "scratch": "#ff7f0e",
}

METHOD_PALETTE = [
    "#555555", "#aec7e8", "#1f77b4", "#9edae5",
    "#17becf", "#2ca02c", "#98df8a", "#ff7f0e",
]

# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_image(path: Path):
    if path and path.exists():
        return np.array(Image.open(path).convert("RGB"))
    return None


def find_image(base_dir: Path, exp_folder: str, obj: str, view: str,
               hdri: str, filename: str) -> Path | None:
    # Try hdri subdirectory first (consistent across all experiments)
    p = base_dir / exp_folder / obj / view / hdri / filename
    if p.exists():
        return p
    # Fallback: directly in view folder (some wet_reg outputs)
    p2 = base_dir / exp_folder / obj / view / filename
    if p2.exists():
        return p2
    return None


def load_metrics_csv(path: Path) -> pd.DataFrame | None:
    if path and path.exists():
        return pd.read_csv(path)
    return None


def obj_short(name: str) -> str:
    if len(name) > 18:
        return name[:8] + "…" + name[-6:]
    return name


def add_label_bar(ax, text: str, color: str, fontsize=9):
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.02, 0.1), 0.96, 0.8,
                                boxstyle="round,pad=0.02",
                                facecolor=color, alpha=0.15,
                                transform=ax.transAxes, zorder=0))
    ax.text(0.5, 0.5, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold",
            transform=ax.transAxes, wrap=True)


# ─── Page 1: Title & Overview ─────────────────────────────────────────────────

def make_title_page(pdf: PdfPages):
    fig = plt.figure(figsize=(17, 11))
    fig.patch.set_facecolor("#f8f9fa")

    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    # Header block
    ax.add_patch(FancyBboxPatch((0.04, 0.80), 0.92, 0.16,
                                boxstyle="round,pad=0.01",
                                facecolor="#2c3e50", transform=ax.transAxes))
    ax.text(0.5, 0.91, "Material State Editing — Results Report",
            ha="center", va="center", color="white",
            fontsize=22, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.83, "Physical state transfer (Wet · Rust · Scratch) using MARBLE-style CLIP-space control + IP-Adapter + SDXL",
            ha="center", va="center", color="#bdc3c7",
            fontsize=12, transform=ax.transAxes)

    # Summary boxes
    summaries = [
        ("💧 WET", "#1f77b4",
         "Baseline → Reg MLP → Denoise sweep\nBest: Reg + Denoise 0.90\n(wet_reg_denoise_090)"),
        ("🔴 RUST", "#d62728",
         "Baseline → Reg MLP → Denoise sweep\nBest: Reg + Denoise 0.90\n(rust_reg_denoise_090)"),
        ("✏️  SCRATCH", "#ff7f0e",
         "Baseline → Reg MLP → Denoise sweep\nBest: Reg + Denoise 0.80\n(scratch_reg_denoise_080)"),
    ]
    for i, (title, color, desc) in enumerate(summaries):
        x = 0.05 + i * 0.31
        ax.add_patch(FancyBboxPatch((x, 0.56), 0.28, 0.20,
                                    boxstyle="round,pad=0.01",
                                    facecolor=color, alpha=0.12,
                                    edgecolor=color, linewidth=1.5,
                                    transform=ax.transAxes))
        ax.text(x + 0.14, 0.73, title,
                ha="center", va="center", color=color,
                fontsize=14, fontweight="bold", transform=ax.transAxes)
        ax.text(x + 0.14, 0.62, desc,
                ha="center", va="center", color="#333",
                fontsize=9, transform=ax.transAxes, linespacing=1.5)

    # Experiment pipeline table
    experiments_info = [
        ["Stage", "Description", "Key Idea"],
        ["Baseline", "Vanilla MARBLE-style MLP (denoise=1.0)",
         "Learn CLIP-space state offset from scratch"],
        ["+ Reg MLP", "Add direction / magnitude / monotonicity losses",
         "Force the offset to be physically consistent"],
        ["+ Strength Scaling\n(Wet only)", "Scale reg MLP offset by 0.75, 0.60, 0.50",
         "Check if offset magnitude is the bottleneck"],
        ["+ Denoise Sweep", "Reg MLP + SDXL denoise ∈ {0.55,0.70,0.80,0.85,0.90}",
         "Control how much diffusion can repaint the object"],
        ["Best ★", "Wet: 0.90 · Rust: 0.90 · Scratch: 0.80",
         "Trade-off between state quality and identity preservation"],
    ]

    header_color = "#2c3e50"
    row_colors   = ["#dfe6e9", "#ecf0f1"]
    col_widths   = [0.18, 0.42, 0.32]
    col_xs       = [0.04, 0.22, 0.64]
    row_h        = 0.054
    top_y        = 0.52

    for r, row in enumerate(experiments_info):
        for c, (cell, cw, cx) in enumerate(zip(row, col_widths, col_xs)):
            bg = header_color if r == 0 else row_colors[r % 2]
            fc = "white" if r == 0 else "#2c3e50"
            ax.add_patch(FancyBboxPatch((cx, top_y - r * row_h), cw - 0.005, row_h - 0.003,
                                        boxstyle="round,pad=0.002",
                                        facecolor=bg, transform=ax.transAxes))
            ax.text(cx + cw / 2 - 0.002, top_y - r * row_h + row_h / 2,
                    cell, ha="center", va="center", color=fc,
                    fontsize=8.5 if r > 0 else 9,
                    fontweight="bold" if r == 0 else "normal",
                    transform=ax.transAxes, linespacing=1.3)

    # Dataset info
    ax.add_patch(FancyBboxPatch((0.04, 0.06), 0.92, 0.20,
                                boxstyle="round,pad=0.01",
                                facecolor="#eaf2ff", edgecolor="#aec7e8",
                                linewidth=1, transform=ax.transAxes))
    dataset_text = (
        "Dataset:  12 objects × 4 views × 4 HDRIs × 6 intensities = 1152 images/state  "
        "  |  Test set: 3 held-out objects × 4 views × 4 HDRIs × 5 intensities = 240 pairs/state\n"
        "Intensities: 0.0 (clean reference)  0.2  0.4  0.6  0.8  1.0   "
        "  |  HDRIs: ferndale_studio_01, ferndale_studio_08, qwantani_dusk, qwantani_noon\n"
        "Metrics:  Direction Alignment ↑   CLIP pred-GT Similarity ↑   Delta Norm Ratio (→1.0)   "
        "Ratio Error ↓   DINO Identity ↑   LPIPS ↓   LAB Color Drift ↓"
    )
    ax.text(0.5, 0.16, dataset_text,
            ha="center", va="center", color="#2c3e50",
            fontsize=8.5, transform=ax.transAxes,
            linespacing=1.6, family="monospace")

    ax.text(0.5, 0.025,
            "★ = best performing method for each state   "
            "  Pages: 1 Title · 2-4 Metrics (per state) · 5-7 Image Comparisons · 8-10 Identity Metrics",
            ha="center", va="center", color="#7f8c8d",
            fontsize=8, transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print("  [1/N] Title page done")


# ─── Metrics Page: direction + ratio + CLIP per state ─────────────────────────

def make_metrics_page(pdf: PdfPages, state: str, cfg: dict, page_num: int):
    df = load_metrics_csv(cfg["metrics_csv"])
    if df is None:
        print(f"  [{page_num}] Metrics CSV not found for {state}, skipping")
        return

    methods_in_csv = df["method"].unique().tolist()
    methods_ordered = sorted(methods_in_csv, key=lambda m: (
        0 if "baseline" in m else
        1 if m.endswith("_reg") else
        2
    ))

    color_map = {m: METHOD_PALETTE[i % len(METHOD_PALETTE)]
                 for i, m in enumerate(methods_ordered)}

    fig = plt.figure(figsize=(17, 11))
    fig.patch.set_facecolor("#f8f9fa")
    fig.suptitle(
        f"{cfg['title']}  ·  Metrics Across All Experiments",
        fontsize=16, fontweight="bold", color=cfg["color"], y=0.97,
    )

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.45, wspace=0.35,
                           top=0.90, bottom=0.10, left=0.07, right=0.97)

    metrics = [
        ("direction_alignment_mean", "Direction Alignment ↑",
         "Cosine similarity between predicted\nand GT CLIP-space edit direction"),
        ("clip_pred_vs_gt_mean",     "CLIP pred–GT Similarity ↑",
         "Cosine similarity of predicted vs\nground-truth CLIP embeddings"),
        ("delta_norm_ratio_mean",    "Delta Norm Ratio (→ 1.0)",
         "Ratio of predicted edit magnitude\nto GT edit magnitude (ideal = 1.0)"),
        ("ratio_error_mean",         "Ratio Error ↓",
         "| pred_magnitude / gt_magnitude − 1 |\n(lower is better)"),
        ("color_corr_pred_vs_gt_mean", "Color Correlation pred–GT ↑",
         "Per-channel Pearson correlation\nbetween predicted and GT images"),
    ]

    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

    for ax_i, (col, ylabel, desc) in enumerate(metrics):
        if col not in df.columns:
            continue
        ax = axes[ax_i]
        for method in methods_ordered:
            sub = df[df["method"] == method].sort_values("intensity")
            if col not in sub.columns:
                continue
            ls = "-" if "best" in method or "★" in method else (
                 "--" if "reg" in method and "denoise" not in method else "-")
            lw = 2.5 if "0.90" in method or "0.80" in method else 1.5
            label = method.replace("_", " ")
            ax.plot(sub["intensity"], sub[col], marker="o", markersize=4,
                    linestyle=ls, linewidth=lw,
                    color=color_map[method], label=label)
        if col == "delta_norm_ratio_mean":
            ax.axhline(1.0, color="green", linestyle=":", linewidth=1.5,
                       label="ideal = 1.0", alpha=0.7)
        ax.set_title(ylabel, fontweight="bold")
        ax.set_xlabel("Intensity")
        ax.set_ylabel(ylabel.split(" ")[0])
        ax.text(0.98, 0.02, desc, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6.5, color="#555",
                linespacing=1.4)

    # Legend in last axes slot
    ax_leg = axes[-1]
    ax_leg.set_axis_off()
    handles = [
        plt.Line2D([0], [0], color=color_map[m], linewidth=2, marker="o",
                   markersize=5, label=m.replace("_", " "))
        for m in methods_ordered
    ]
    handles.append(plt.Line2D([0], [0], color="green", linewidth=1.5,
                               linestyle=":", label="Ideal ratio = 1.0"))
    ax_leg.legend(handles=handles, loc="center", frameon=True,
                  title="Methods  (★ = best)", title_fontsize=9,
                  fontsize=8, borderpad=1)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print(f"  [{page_num}] Metrics page for {state} done")


# ─── Image Grid: one experiment ───────────────────────────────────────────────

def make_image_grid_page(pdf: PdfPages, state: str, cfg: dict,
                         obj: str, view: str, hdri: str, page_num: int):
    """
    One page per state showing ALL experiments stacked.
    Columns: Ref Clean | GT 0.2 | GT 0.6 | GT 1.0 || Pred 0.2 | Pred 0.6 | Pred 1.0
    Rows: each experiment
    """
    experiments = cfg["experiments"]
    base_dir    = cfg["base_dir"]

    n_exp  = len(experiments)
    n_cols = 7   # ref + 3 GT + 3 Pred

    fig = plt.figure(figsize=(17, 2.5 * n_exp + 1.5))
    fig.patch.set_facecolor("#f8f9fa")

    title = (f"{cfg['title']}  ·  Image Comparisons\n"
             f"Object: {obj_short(obj)}   View: {view}   HDRI: {HDRI_SHORT.get(hdri, hdri)}")
    fig.suptitle(title, fontsize=13, fontweight="bold",
                 color=cfg["color"], y=0.99)

    gs = gridspec.GridSpec(n_exp + 1, n_cols, figure=fig,
                           hspace=0.08, wspace=0.04,
                           top=0.93, bottom=0.03,
                           left=0.10, right=0.99)

    # Column headers (row 0)
    col_headers = [
        "Reference\n(Clean)",
        "GT  0.2", "GT  0.6", "GT  1.0",
        "Pred  0.2", "Pred  0.6", "Pred  1.0",
    ]
    for c, header in enumerate(col_headers):
        ax = fig.add_subplot(gs[0, c])
        bg = "#d5e8d4" if c > 3 else ("#dae8fc" if c > 0 else "#ffe6cc")
        add_label_bar(ax, header, bg, fontsize=8)

    for r, (exp_label, exp_folder, pred_prefix) in enumerate(experiments):
        # Row label on the left side
        ax_label = fig.add_axes([0.0, 0, 0.001, 0.001])   # placeholder
        ax_label.set_axis_off()

        # Load reference (from first experiment folder for consistency)
        ref_path = find_image(base_dir, exp_folder, obj, view, hdri, "reference_clean.png")
        ref_img  = load_image(ref_path)

        for c in range(n_cols):
            ax = fig.add_subplot(gs[r + 1, c])
            ax.set_axis_off()

            if c == 0:
                # Reference clean
                if ref_img is not None:
                    ax.imshow(ref_img)
                else:
                    ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                            fontsize=8, color="red", transform=ax.transAxes)
                # Experiment label as y-axis title
                ax.set_ylabel(exp_label, fontsize=7.5, rotation=0,
                              labelpad=5, ha="right", va="center",
                              fontweight="bold" if "★" in exp_label else "normal",
                              color=cfg["color"] if "★" in exp_label else "#333")
                ax.yaxis.set_label_position("left")
                ax.set_yticks([])
                ax.set_xticks([])
                ax.set_axis_on()
                ax.spines[:].set_visible(False)
                continue

            gt_intensities   = [0.2, 0.6, 1.0]
            pred_intensities = [0.2, 0.6, 1.0]

            if c <= 3:
                inten = gt_intensities[c - 1]
                fname = f"gt_intensity_{inten:.1f}.png"
                border_color = "#aec7e8"
            else:
                inten = pred_intensities[c - 4]
                fname = f"{pred_prefix}_{inten:.1f}.png"
                border_color = "#98df8a" if "★" in exp_label else "#d5e8d4"

            img_path = find_image(base_dir, exp_folder, obj, view, hdri, fname)
            img = load_image(img_path)

            if img is not None:
                ax.imshow(img)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(border_color)
                    spine.set_linewidth(2.0 if "★" in exp_label else 0.5)
            else:
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        fontsize=7, color="#aaa", transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print(f"  [{page_num}] Image grid ({state}, {obj_short(obj)}, {view}, {HDRI_SHORT.get(hdri, hdri)}) done")


# ─── Multi-view page: show same experiment across views ───────────────────────

def make_multiview_page(pdf: PdfPages, state: str, cfg: dict,
                        obj: str, hdri: str, page_num: int):
    """
    4 rows = 4 views.  Columns: Ref | GT 0.2 | GT 0.6 | GT 1.0 | Pred 0.2 | Pred 0.6 | Pred 1.0
    Only for the BEST experiment.
    """
    best_exp = next((e for e in cfg["experiments"] if "★" in e[0]), cfg["experiments"][-1])
    exp_label, exp_folder, pred_prefix = best_exp
    base_dir = cfg["base_dir"]
    views = [f"view_{i}" for i in range(4)]

    fig = plt.figure(figsize=(17, 12))
    fig.patch.set_facecolor("#f8f9fa")
    fig.suptitle(
        f"{cfg['title']}  ·  Best Method ({exp_label.replace(' ★','').strip()}) — All 4 Views\n"
        f"Object: {obj_short(obj)}   HDRI: {HDRI_SHORT.get(hdri, hdri)}",
        fontsize=13, fontweight="bold", color=cfg["color"], y=0.99,
    )

    n_cols = 7
    gs = gridspec.GridSpec(5, n_cols, figure=fig,
                           hspace=0.08, wspace=0.04,
                           top=0.92, bottom=0.03, left=0.08, right=0.99)

    col_headers = ["Reference\n(Clean)", "GT  0.2", "GT  0.6", "GT  1.0",
                   "Pred  0.2", "Pred  0.6", "Pred  1.0"]
    for c, header in enumerate(col_headers):
        ax = fig.add_subplot(gs[0, c])
        bg = "#d5e8d4" if c > 3 else ("#dae8fc" if c > 0 else "#ffe6cc")
        add_label_bar(ax, header, bg, fontsize=8)

    for r, view in enumerate(views):
        for c in range(n_cols):
            ax = fig.add_subplot(gs[r + 1, c])
            ax.set_axis_off()

            if c == 0:
                ref_img = load_image(find_image(base_dir, exp_folder, obj, view, hdri, "reference_clean.png"))
                if ref_img is not None:
                    ax.imshow(ref_img)
                ax.set_ylabel(view, fontsize=9, rotation=0,
                              labelpad=5, ha="right", va="center", fontweight="bold")
                ax.yaxis.set_label_position("left")
                ax.set_yticks([])
                ax.set_xticks([])
                ax.set_axis_on()
                ax.spines[:].set_visible(False)
                continue

            if c <= 3:
                inten = [0.2, 0.6, 1.0][c - 1]
                fname = f"gt_intensity_{inten:.1f}.png"
            else:
                inten = [0.2, 0.6, 1.0][c - 4]
                fname = f"{pred_prefix}_{inten:.1f}.png"

            img = load_image(find_image(base_dir, exp_folder, obj, view, hdri, fname))
            if img is not None:
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        fontsize=7, color="#aaa", transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print(f"  [{page_num}] Multi-view page ({state}, best, {obj_short(obj)}) done")


# ─── Identity Metrics Page ────────────────────────────────────────────────────

def make_identity_page(pdf: PdfPages, state: str, cfg: dict, page_num: int):
    df = load_metrics_csv(cfg["identity_csv"])
    if df is None:
        print(f"  [{page_num}] Identity CSV not found for {state}, skipping")
        return

    df = df[df["task"] == state].copy() if "task" in df.columns else df

    methods = df["method"].unique().tolist()
    color_map = {m: METHOD_PALETTE[i % len(METHOD_PALETTE)]
                 for i, m in enumerate(methods)}

    fig = plt.figure(figsize=(17, 11))
    fig.patch.set_facecolor("#f8f9fa")
    fig.suptitle(
        f"{cfg['title']}  ·  Identity Preservation Metrics",
        fontsize=16, fontweight="bold", color=cfg["color"], y=0.97,
    )

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.50, wspace=0.35,
                           top=0.90, bottom=0.10, left=0.07, right=0.97)

    id_metrics = [
        ("dino_clean_pred_mean",    "DINO Identity Similarity ↑",
         "cosine(DINO(clean), DINO(pred))\nHigher = better identity preserved"),
        ("lpips_clean_pred_mean",   "LPIPS Clean–Pred ↓",
         "Perceptual distance from clean input\nLower = more identity preserved"),
        ("lab_drift_clean_pred_mean","LAB Color Drift ↓",
         "Mean ΔE in LAB colorspace (object mask)\nLower = less color shift"),
        ("dino_pred_gt_mean",       "DINO pred–GT Similarity ↑",
         "cosine(DINO(pred), DINO(GT))\nHigher = prediction closer to GT"),
        ("lpips_pred_gt_mean",      "LPIPS pred–GT ↓",
         "Perceptual distance from GT\nLower = prediction closer to GT"),
    ]

    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

    for ax_i, (col, ylabel, desc) in enumerate(id_metrics):
        if col not in df.columns:
            continue
        ax = axes[ax_i]
        for method in methods:
            sub = df[df["method"] == method].sort_values("intensity")
            if sub.empty or col not in sub.columns:
                continue
            lw = 2.5 if method == cfg["best_method_csv"] else 1.5
            label = method.replace("_", " ")
            ax.plot(sub["intensity"], sub[col], marker="o", markersize=4,
                    linewidth=lw, color=color_map[method], label=label)
        ax.set_title(ylabel, fontweight="bold")
        ax.set_xlabel("Intensity")
        ax.text(0.98, 0.02, desc, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6.5, color="#555",
                linespacing=1.4)

    # Legend
    ax_leg = axes[-1]
    ax_leg.set_axis_off()
    handles = [
        plt.Line2D([0], [0], color=color_map[m], linewidth=2, marker="o",
                   markersize=5,
                   label=m.replace("_", " ") + (" ★" if m == cfg["best_method_csv"] else ""))
        for m in methods
    ]
    ax_leg.legend(handles=handles, loc="center", frameon=True,
                  title="Methods  (★ = best)", title_fontsize=9,
                  fontsize=8, borderpad=1)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print(f"  [{page_num}] Identity metrics page for {state} done")


# ─── Best vs Baseline Comparison Page ─────────────────────────────────────────

def make_best_vs_baseline_page(pdf: PdfPages, state: str, cfg: dict,
                                obj: str, view: str, page_num: int):
    """
    Side-by-side: baseline vs best, across all 4 HDRIs.
    Shows only intensities 0.4, 0.8, 1.0 to keep it concise.
    """
    base_dir   = cfg["base_dir"]
    experiments = cfg["experiments"]

    baseline_exp = experiments[0]
    best_exp = next((e for e in experiments if "★" in e[0]), experiments[-1])

    show_intensities = [0.4, 0.8, 1.0]
    n_cols = 1 + len(show_intensities) * 2   # ref + 3 baseline + 3 best

    n_hdris = len(HDRIS)
    fig = plt.figure(figsize=(17, 3.0 * n_hdris + 1.5))
    fig.patch.set_facecolor("#f8f9fa")
    fig.suptitle(
        f"{cfg['title']}  ·  Baseline vs Best Method — All HDRIs\n"
        f"Object: {obj_short(obj)}   View: {view}",
        fontsize=13, fontweight="bold", color=cfg["color"], y=0.99,
    )

    gs = gridspec.GridSpec(n_hdris + 1, n_cols, figure=fig,
                           hspace=0.10, wspace=0.04,
                           top=0.93, bottom=0.03, left=0.10, right=0.99)

    bline_label = baseline_exp[0]
    best_label  = best_exp[0]
    col_headers = (
        ["Reference\n(Clean)"] +
        [f"Baseline\n{i:.1f}" for i in show_intensities] +
        [f"{best_label.replace(' ★','').strip()}\n{i:.1f}" for i in show_intensities]
    )
    for c, header in enumerate(col_headers):
        ax = fig.add_subplot(gs[0, c])
        bg = "#d5e8d4" if c > len(show_intensities) else (
             "#ffddcc" if c > 0 else "#ffe6cc")
        add_label_bar(ax, header, bg, fontsize=7.5)

    for r, hdri in enumerate(HDRIS):
        for c in range(n_cols):
            ax = fig.add_subplot(gs[r + 1, c])
            ax.set_axis_off()

            if c == 0:
                ref_img = load_image(
                    find_image(base_dir, best_exp[1], obj, view, hdri, "reference_clean.png")
                    or find_image(base_dir, baseline_exp[1], obj, view, hdri, "reference_clean.png")
                )
                if ref_img is not None:
                    ax.imshow(ref_img)
                ax.set_ylabel(HDRI_SHORT.get(hdri, hdri), fontsize=8,
                              rotation=0, labelpad=5, ha="right", va="center")
                ax.yaxis.set_label_position("left")
                ax.set_yticks([])
                ax.set_xticks([])
                ax.set_axis_on()
                ax.spines[:].set_visible(False)
                continue

            is_best = c > len(show_intensities)
            inten   = show_intensities[(c - 1) % len(show_intensities)]
            exp     = best_exp if is_best else baseline_exp
            _, exp_folder, pred_prefix = exp
            fname = f"{pred_prefix}_{inten:.1f}.png"

            img = load_image(find_image(base_dir, exp_folder, obj, view, hdri, fname))
            if img is not None:
                ax.imshow(img)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color("#98df8a" if is_best else "#ffbbaa")
                    spine.set_linewidth(1.5)
            else:
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        fontsize=7, color="#aaa", transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print(f"  [{page_num}] Baseline vs Best page ({state}, {obj_short(obj)}, {view}) done")


# ─── Per-object page: all 3 test objects, best method ─────────────────────────

def make_all_objects_page(pdf: PdfPages, state: str, cfg: dict,
                           view: str, hdri: str, page_num: int):
    base_dir    = cfg["base_dir"]
    best_exp    = next((e for e in cfg["experiments"] if "★" in e[0]), cfg["experiments"][-1])
    _, exp_folder, pred_prefix = best_exp

    show_inten = [0.2, 0.4, 0.6, 0.8, 1.0]
    n_cols = 1 + len(show_inten)   # ref + 5 predictions

    fig = plt.figure(figsize=(17, 4.5 * len(TEST_OBJECTS) + 1.5))
    fig.patch.set_facecolor("#f8f9fa")
    fig.suptitle(
        f"{cfg['title']}  ·  Best Method — All 3 Test Objects\n"
        f"View: {view}   HDRI: {HDRI_SHORT.get(hdri, hdri)}",
        fontsize=13, fontweight="bold", color=cfg["color"], y=0.99,
    )

    gs = gridspec.GridSpec(len(TEST_OBJECTS) + 1, n_cols, figure=fig,
                           hspace=0.12, wspace=0.04,
                           top=0.92, bottom=0.03, left=0.11, right=0.99)

    col_headers = ["Reference\n(Clean)"] + [f"Pred\n{i:.1f}" for i in show_inten]
    for c, header in enumerate(col_headers):
        ax = fig.add_subplot(gs[0, c])
        bg = "#d5e8d4" if c > 0 else "#ffe6cc"
        add_label_bar(ax, header, bg, fontsize=8)

    for r, obj in enumerate(TEST_OBJECTS):
        for c in range(n_cols):
            ax = fig.add_subplot(gs[r + 1, c])
            ax.set_axis_off()

            if c == 0:
                ref_img = load_image(find_image(base_dir, exp_folder, obj, view, hdri, "reference_clean.png"))
                if ref_img is not None:
                    ax.imshow(ref_img)
                ax.set_ylabel(obj_short(obj), fontsize=8, rotation=0,
                              labelpad=5, ha="right", va="center", fontweight="bold")
                ax.yaxis.set_label_position("left")
                ax.set_yticks([])
                ax.set_xticks([])
                ax.set_axis_on()
                ax.spines[:].set_visible(False)
                continue

            inten = show_inten[c - 1]
            fname = f"{pred_prefix}_{inten:.1f}.png"
            img = load_image(find_image(base_dir, exp_folder, obj, view, hdri, fname))
            if img is not None:
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        fontsize=7, color="#aaa", transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print(f"  [{page_num}] All-objects page ({state}) done")


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Visualize material state editing results")
    p.add_argument("--out",    default="material_state_results_report.pdf",
                   help="Output PDF filename")
    p.add_argument("--state",  choices=["wet", "rust", "scratch"],
                   help="Only generate pages for this state")
    p.add_argument("--object", default=None,
                   help="Override test object name (default: 037_Jarra_Chuquibamba)")
    p.add_argument("--view",   default="view_0",
                   help="Default view for image pages (default: view_0)")
    p.add_argument("--hdri",   default="ferndale_studio_01_4k",
                   help="Default HDRI for image pages")
    return p.parse_args()


def main():
    args = parse_args()

    default_obj  = args.object or "037_Jarra_Chuquibamba"
    default_view = args.view
    default_hdri = args.hdri
    out_path     = BASE / args.out

    states = [args.state] if args.state else ["wet", "rust", "scratch"]

    print(f"\nGenerating report → {out_path}")
    print(f"States: {states}")
    print(f"Object: {default_obj}  View: {default_view}  HDRI: {default_hdri}\n")

    page = 1
    with PdfPages(out_path) as pdf:

        # ── Title page
        make_title_page(pdf)
        page += 1

        for state in states:
            cfg = STATE_CONFIG[state]
            print(f"\n{'─'*50}")
            print(f"  State: {state.upper()}")
            print(f"{'─'*50}")

            # ── Metrics comparison
            make_metrics_page(pdf, state, cfg, page)
            page += 1

            # ── Image comparison: all experiments, default object/view/hdri
            make_image_grid_page(pdf, state, cfg,
                                 default_obj, default_view, default_hdri, page)
            page += 1

            # ── Multi-view: best method, default object
            make_multiview_page(pdf, state, cfg, default_obj, default_hdri, page)
            page += 1

            # ── Baseline vs Best, across all HDRIs
            make_best_vs_baseline_page(pdf, state, cfg,
                                       default_obj, default_view, page)
            page += 1

            # ── All 3 test objects, best method
            make_all_objects_page(pdf, state, cfg, default_view, default_hdri, page)
            page += 1

            # ── Identity metrics
            make_identity_page(pdf, state, cfg, page)
            page += 1

        # PDF metadata
        d = pdf.infodict()
        d["Title"]   = "Material State Editing — Results Report"
        d["Subject"] = "Wet / Rust / Scratch state editing experiments"
        d["Keywords"] = "MARBLE CLIP IP-Adapter SDXL material state editing"

    print(f"\n✓ Done — saved to:  {out_path}")
    print(f"  Total pages: ~{page - 1}")


if __name__ == "__main__":
    main()
