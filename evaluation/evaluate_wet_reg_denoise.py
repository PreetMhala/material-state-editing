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

IMAGE_ENCODER_PATH = "/home/pmhala/marble/models/image_encoder"

DEVICE = "cuda"
IMAGE_SIZE = 512

INTENSITIES = [0.2, 0.4, 0.6, 0.8, 1.0]
DENOISE_STRENGTHS = [0.85, 0.70, 0.55]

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
    leaves = []

    for clean_path in root.rglob("reference_clean.png"):
        leaf = clean_path.parent
        rel = leaf.relative_to(root)

        if len(rel.parts) == 3:
            leaves.append(leaf)

    return sorted(leaves)


def evaluate_denoise(denoise_strength: float):
    output_root = Path(
        f"/home/pmhala/marble/test_wet_reg_denoise_{denoise_strength:.2f}_output_all_views"
    )

    results_csv = Path(
        f"/home/pmhala/marble/train_wet_reg_denoise/evaluation_denoise_{denoise_strength:.2f}_results.csv"
    )

    summary_csv = Path(
        f"/home/pmhala/marble/train_wet_reg_denoise/evaluation_denoise_{denoise_strength:.2f}_summary.csv"
    )

    if not output_root.exists():
        raise RuntimeError(f"Missing output folder: {output_root}")

    leaf_dirs = find_leaf_dirs(output_root)

    print("\n" + "=" * 100)
    print(f"Evaluating denoise={denoise_strength:.2f}")
    print(f"Output root: {output_root}")
    print(f"Leaf folders: {len(leaf_dirs)}")
    print("=" * 100)

    rows = []

    header = [
        "object",
        "view",
        "hdri",
        "intensity",
        "denoise_strength",
        "direction_alignment",
        "clip_pred_vs_gt",
        "clip_pred_vs_clean",
        "clip_gt_vs_clean",
        "pred_delta_norm",
        "gt_delta_norm",
        "delta_norm_ratio",
        "ratio_error",
        "color_corr_pred_vs_gt",
    ]

    for leaf in leaf_dirs:
        rel = leaf.relative_to(output_root)
        obj, view, hdri = rel.parts

        clean_path = leaf / "reference_clean.png"
        clean_img = load_rgb(clean_path)
        clean_emb = clip_embed(clean_img)

        for intensity in INTENSITIES:
            pred_path = leaf / (
                f"predicted_wet_reg_denoise_{denoise_strength:.2f}_{intensity:.1f}.png"
            )
            gt_path = leaf / f"gt_intensity_{intensity:.1f}.png"

            if not pred_path.exists():
                print(f"Missing predicted: {pred_path}")
                continue

            if not gt_path.exists():
                print(f"Missing GT: {gt_path}")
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
            ratio_error = abs(ratio - 1.0) if np.isfinite(ratio) else float("nan")

            row = {
                "object": obj,
                "view": view,
                "hdri": hdri,
                "intensity": intensity,
                "denoise_strength": denoise_strength,
                "direction_alignment": round(cosine(pred_delta, gt_delta), 5),
                "clip_pred_vs_gt": round(cosine(pred_emb, gt_emb), 5),
                "clip_pred_vs_clean": round(cosine(pred_emb, clean_emb), 5),
                "clip_gt_vs_clean": round(cosine(gt_emb, clean_emb), 5),
                "pred_delta_norm": round(pred_norm, 5),
                "gt_delta_norm": round(gt_norm, 5),
                "delta_norm_ratio": round(ratio, 5),
                "ratio_error": round(ratio_error, 5),
                "color_corr_pred_vs_gt": round(
                    color_histogram_correlation(pred_img, gt_img), 5
                ),
            }

            rows.append(row)

    results_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(results_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []

    print(
        f"{'Denoise':>8} | {'Intensity':>10} | {'N':>4} | "
        f"{'Direction↑':>11} | {'CLIP p-gt↑':>11} | "
        f"{'|predΔ|':>9} | {'|gtΔ|':>9} | "
        f"{'ratio':>8} | {'ratio_err↓':>11} | {'Color↑':>8}"
    )
    print("-" * 112)

    for intensity in INTENSITIES:
        subset = [r for r in rows if r["intensity"] == intensity]

        if not subset:
            continue

        def mean(key):
            return float(np.mean([r[key] for r in subset]))

        summary = {
            "denoise_strength": denoise_strength,
            "intensity": intensity,
            "n": len(subset),
            "direction_alignment_mean": round(mean("direction_alignment"), 5),
            "clip_pred_vs_gt_mean": round(mean("clip_pred_vs_gt"), 5),
            "pred_delta_norm_mean": round(mean("pred_delta_norm"), 5),
            "gt_delta_norm_mean": round(mean("gt_delta_norm"), 5),
            "delta_norm_ratio_mean": round(mean("delta_norm_ratio"), 5),
            "ratio_error_mean": round(mean("ratio_error"), 5),
            "color_corr_pred_vs_gt_mean": round(mean("color_corr_pred_vs_gt"), 5),
        }

        summary_rows.append(summary)

        print(
            f"{denoise_strength:>8.2f} | {intensity:>10.1f} | {len(subset):>4} | "
            f"{summary['direction_alignment_mean']:>11.5f} | "
            f"{summary['clip_pred_vs_gt_mean']:>11.5f} | "
            f"{summary['pred_delta_norm_mean']:>9.5f} | "
            f"{summary['gt_delta_norm_mean']:>9.5f} | "
            f"{summary['delta_norm_ratio_mean']:>8.5f} | "
            f"{summary['ratio_error_mean']:>11.5f} | "
            f"{summary['color_corr_pred_vs_gt_mean']:>8.5f}"
        )

    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "denoise_strength",
                "intensity",
                "n",
                "direction_alignment_mean",
                "clip_pred_vs_gt_mean",
                "pred_delta_norm_mean",
                "gt_delta_norm_mean",
                "delta_norm_ratio_mean",
                "ratio_error_mean",
                "color_corr_pred_vs_gt_mean",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSaved full results: {results_csv}")
    print(f"Saved summary: {summary_csv}")
    print(f"Total evaluated: {len(rows)}")


def main():
    for denoise_strength in DENOISE_STRENGTHS:
        evaluate_denoise(denoise_strength)


if __name__ == "__main__":
    main()

