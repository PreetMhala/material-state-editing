import os
import sys
sys.path.insert(0, "/home/pmhala/marble")

import csv
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
import cv2

# ============================================================
# CONFIG
# ============================================================

OUTPUT_ROOT = Path("/home/pmhala/marble/test_rust_output_all_views")
IMAGE_ENCODER_PATH = "/home/pmhala/marble/models/image_encoder"

RESULTS_CSV = Path("/home/pmhala/marble/train_rust/evaluation_direction_results_all_views.csv")
SUMMARY_CSV = Path("/home/pmhala/marble/train_rust/evaluation_direction_summary_all_views.csv")

DEVICE = "cuda"
IMAGE_SIZE = 512
INTENSITIES = [0.2, 0.4, 0.6, 0.8, 1.0]

# ============================================================

print("Loading CLIP encoder...")
clip_encoder = CLIPVisionModelWithProjection.from_pretrained(IMAGE_ENCODER_PATH)
clip_encoder = clip_encoder.to(DEVICE, dtype=torch.float16).eval()
clip_processor = CLIPImageProcessor()


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))


@torch.no_grad()
def clip_embed(img: Image.Image) -> torch.Tensor:
    pixels = clip_processor(images=img, return_tensors="pt").pixel_values
    emb = clip_encoder(pixels.to(DEVICE, dtype=torch.float16)).image_embeds
    return emb.squeeze(0).float()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def color_histogram_correlation(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.array(img_a)
    b = np.array(img_b)

    corrs = []
    for ch in range(3):
        h_a = cv2.calcHist([a], [ch], None, [64], [0, 256])
        h_b = cv2.calcHist([b], [ch], None, [64], [0, 256])

        cv2.normalize(h_a, h_a)
        cv2.normalize(h_b, h_b)

        corrs.append(cv2.compareHist(h_a, h_b, cv2.HISTCMP_CORREL))

    return float(np.mean(corrs))


def find_leaf_dirs(root: Path):
    """
    Expected:
      test_rust_output_all_views/
        object/
          view_N/
            hdri/
              reference_clean.png
              gt_intensity_0.2.png
              predicted_rust_0.2.png
    """
    leaves = []

    for clean_path in root.rglob("reference_clean.png"):
        leaf = clean_path.parent
        rel = leaf.relative_to(root)

        if len(rel.parts) == 3:
            leaves.append(leaf)

    return sorted(leaves)


def main():
    if not OUTPUT_ROOT.exists():
        raise RuntimeError(f"Missing output folder: {OUTPUT_ROOT}")

    leaf_dirs = find_leaf_dirs(OUTPUT_ROOT)
    print(f"Found leaf folders: {len(leaf_dirs)}")

    if len(leaf_dirs) == 0:
        raise RuntimeError("No reference_clean.png files found.")

    rows = []

    header = [
        "object",
        "view",
        "hdri",
        "intensity",

        # Primary metric
        "direction_alignment",

        # Secondary CLIP metrics
        "clip_pred_vs_gt",
        "clip_pred_vs_clean",
        "clip_gt_vs_clean",
        "pred_delta_norm",
        "gt_delta_norm",
        "delta_norm_ratio",

        # Color sanity checks
        "color_corr_pred_vs_gt",
        "color_corr_pred_vs_clean",
        "color_corr_gt_vs_clean",
    ]

    for leaf in leaf_dirs:
        rel = leaf.relative_to(OUTPUT_ROOT)
        obj, view, hdri = rel.parts

        clean_path = leaf / "reference_clean.png"
        clean_img = load_rgb(clean_path)
        clean_emb = clip_embed(clean_img)

        print(f"\nEvaluating: {obj} | {view} | {hdri}")

        for intensity in INTENSITIES:
            pred_path = leaf / f"predicted_rust_{intensity:.1f}.png"
            gt_path = leaf / f"gt_intensity_{intensity:.1f}.png"

            if not pred_path.exists():
                print(f"  Missing predicted: {pred_path}")
                continue

            if not gt_path.exists():
                print(f"  Missing GT: {gt_path}")
                continue

            pred_img = load_rgb(pred_path)
            gt_img = load_rgb(gt_path)

            pred_emb = clip_embed(pred_img)
            gt_emb = clip_embed(gt_img)

            pred_delta = pred_emb - clean_emb
            gt_delta = gt_emb - clean_emb

            pred_norm = pred_delta.norm().item()
            gt_norm = gt_delta.norm().item()
            ratio = pred_norm / gt_norm if gt_norm > 1e-8 else float("nan")

            row = {
                "object": obj,
                "view": view,
                "hdri": hdri,
                "intensity": intensity,

                "direction_alignment": round(cosine(pred_delta, gt_delta), 5),

                "clip_pred_vs_gt": round(cosine(pred_emb, gt_emb), 5),
                "clip_pred_vs_clean": round(cosine(pred_emb, clean_emb), 5),
                "clip_gt_vs_clean": round(cosine(gt_emb, clean_emb), 5),
                "pred_delta_norm": round(pred_norm, 5),
                "gt_delta_norm": round(gt_norm, 5),
                "delta_norm_ratio": round(ratio, 5),

                "color_corr_pred_vs_gt": round(color_histogram_correlation(pred_img, gt_img), 5),
                "color_corr_pred_vs_clean": round(color_histogram_correlation(pred_img, clean_img), 5),
                "color_corr_gt_vs_clean": round(color_histogram_correlation(gt_img, clean_img), 5),
            }

            rows.append(row)

            print(
                f"  intensity={intensity:.1f} | "
                f"direction↑={row['direction_alignment']:.4f} | "
                f"|predΔ|={row['pred_delta_norm']:.4f} | "
                f"|gtΔ|={row['gt_delta_norm']:.4f} | "
                f"ratio={row['delta_norm_ratio']:.3f} | "
                f"color↑={row['color_corr_pred_vs_gt']:.4f}"
            )

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 100)
    print("SUMMARY BY INTENSITY")
    print("=" * 100)

    summary_header = [
        "intensity",
        "n",
        "direction_alignment_mean",
        "clip_pred_vs_gt_mean",
        "pred_delta_norm_mean",
        "gt_delta_norm_mean",
        "delta_norm_ratio_mean",
        "color_corr_pred_vs_gt_mean",
    ]

    summary_rows = []

    print(
        f"{'Intensity':>10} | {'N':>4} | {'Direction↑':>11} | "
        f"{'CLIP p-gt↑':>11} | {'|predΔ|':>9} | {'|gtΔ|':>9} | "
        f"{'ratio':>8} | {'Color↑':>8}"
    )
    print("-" * 100)

    for intensity in INTENSITIES:
        subset = [r for r in rows if r["intensity"] == intensity]

        if not subset:
            continue

        def mean(key):
            return float(np.mean([r[key] for r in subset]))

        summary = {
            "intensity": intensity,
            "n": len(subset),
            "direction_alignment_mean": round(mean("direction_alignment"), 5),
            "clip_pred_vs_gt_mean": round(mean("clip_pred_vs_gt"), 5),
            "pred_delta_norm_mean": round(mean("pred_delta_norm"), 5),
            "gt_delta_norm_mean": round(mean("gt_delta_norm"), 5),
            "delta_norm_ratio_mean": round(mean("delta_norm_ratio"), 5),
            "color_corr_pred_vs_gt_mean": round(mean("color_corr_pred_vs_gt"), 5),
        }

        summary_rows.append(summary)

        print(
            f"{intensity:>10.1f} | {len(subset):>4} | "
            f"{summary['direction_alignment_mean']:>11.5f} | "
            f"{summary['clip_pred_vs_gt_mean']:>11.5f} | "
            f"{summary['pred_delta_norm_mean']:>9.5f} | "
            f"{summary['gt_delta_norm_mean']:>9.5f} | "
            f"{summary['delta_norm_ratio_mean']:>8.5f} | "
            f"{summary['color_corr_pred_vs_gt_mean']:>8.5f}"
        )

    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_header)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSaved full results to:")
    print(RESULTS_CSV)

    print("\nSaved summary to:")
    print(SUMMARY_CSV)

    print(f"\nTotal evaluated prediction-GT pairs: {len(rows)}")


if __name__ == "__main__":
    main()
