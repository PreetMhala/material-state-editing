import os
import sys
sys.path.insert(0, "/home/pmhala/marble")

import csv
import math
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path
import cv2
import timm
from torchvision import transforms
import lpips

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DINO_MODEL_NAME = "vit_base_patch14_dinov2"
IMAGE_SIZE_DINO = 518
IMAGE_SIZE_LPIPS = 256

OUTPUT_DIR = Path("/home/pmhala/marble/identity_metrics_scratch")
RESULTS_CSV = OUTPUT_DIR / "identity_metrics_scratch_full_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "identity_metrics_scratch_summary.csv"

INTENSITIES = [0.2, 0.4, 0.6, 0.8, 1.0]

METHODS = [
    {
        "task": "scratch",
        "method": "scratch_baseline",
        "root": Path("/home/pmhala/marble/test_scratch_output_all_views"),
        "pred_template": "predicted_scratch_{intensity:.1f}.png",
    },
    {
        "task": "scratch",
        "method": "scratch_reg_denoise_080",
        "root": Path("/home/pmhala/marble/test_scratch_reg_denoise_0.80_output_all_views"),
        "pred_template": "predicted_scratch_reg_denoise_0.80_{intensity:.1f}.png",
    },
]

print(f"Using device: {DEVICE}")

print(f"Loading DINO model from timm: {DINO_MODEL_NAME}")
dino_model = timm.create_model(DINO_MODEL_NAME, pretrained=True, num_classes=0)
dino_model = dino_model.to(DEVICE).eval()

dino_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE_DINO, IMAGE_SIZE_DINO)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

print("Loading LPIPS model...")
lpips_model = lpips.LPIPS(net="alex")
lpips_model = lpips_model.to(DEVICE).eval()


def load_rgb(path: Path, size=None) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.BICUBIC)
    return img


@torch.no_grad()
def dino_embed(img: Image.Image) -> torch.Tensor:
    x = dino_transform(img).unsqueeze(0).to(DEVICE)
    emb = dino_model(x)
    emb = F.normalize(emb.float(), dim=1)
    return emb.squeeze(0).cpu()


def image_to_lpips_tensor(img: Image.Image) -> torch.Tensor:
    img = img.resize((IMAGE_SIZE_LPIPS, IMAGE_SIZE_LPIPS), Image.BICUBIC)
    arr = np.array(img).astype(np.float32) / 255.0
    ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    ten = ten * 2.0 - 1.0
    return ten.to(DEVICE)


@torch.no_grad()
def lpips_distance(img_a: Image.Image, img_b: Image.Image) -> float:
    ta = image_to_lpips_tensor(img_a)
    tb = image_to_lpips_tensor(img_b)
    val = lpips_model(ta, tb)
    return float(val.item())


def make_object_mask_from_white_bg(clean_img: Image.Image) -> np.ndarray:
    arr = np.array(clean_img.convert("RGB"))
    mask = np.any(arr < 245, axis=2)
    mask = mask.astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask > 0


def masked_lab_color_drift(img_a: Image.Image, img_b: Image.Image, mask: np.ndarray) -> float:
    a = np.array(img_a.convert("RGB"))
    b = np.array(img_b.convert("RGB"))

    if a.shape[:2] != mask.shape:
        mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
        mask_img = mask_img.resize((a.shape[1], a.shape[0]), Image.NEAREST)
        mask = np.array(mask_img) > 0

    if mask.sum() < 10:
        return float("nan")

    a_lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    b_lab = cv2.cvtColor(b, cv2.COLOR_RGB2LAB).astype(np.float32)

    diff = a_lab - b_lab
    dist = np.sqrt(np.sum(diff ** 2, axis=2))

    return float(np.mean(dist[mask]))


def masked_rgb_mean_drift(img_a: Image.Image, img_b: Image.Image, mask: np.ndarray) -> float:
    a = np.array(img_a.convert("RGB")).astype(np.float32) / 255.0
    b = np.array(img_b.convert("RGB")).astype(np.float32) / 255.0

    if a.shape[:2] != mask.shape:
        mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
        mask_img = mask_img.resize((a.shape[1], a.shape[0]), Image.NEAREST)
        mask = np.array(mask_img) > 0

    if mask.sum() < 10:
        return float("nan")

    diff = a - b
    dist = np.sqrt(np.sum(diff ** 2, axis=2))

    return float(np.mean(dist[mask]))


def find_leaf_dirs(root: Path):
    leaves = []
    for clean_path in root.rglob("reference_clean.png"):
        leaf = clean_path.parent
        rel = leaf.relative_to(root)
        if len(rel.parts) == 3:
            leaves.append(leaf)
    return sorted(leaves)


def evaluate_method(cfg):
    task = cfg["task"]
    method = cfg["method"]
    root = cfg["root"]

    if not root.exists():
        print(f"Skipping missing root: {root}")
        return []

    print("\n" + "=" * 110)
    print(f"Evaluating identity metrics: task={task}, method={method}")
    print(f"Root: {root}")
    print("=" * 110)

    leaf_dirs = find_leaf_dirs(root)
    print(f"Leaf folders: {len(leaf_dirs)}")

    rows = []

    for leaf_idx, leaf in enumerate(leaf_dirs):
        rel = leaf.relative_to(root)
        obj, view, hdri = rel.parts

        clean_path = leaf / "reference_clean.png"
        if not clean_path.exists():
            continue

        clean_img_full = load_rgb(clean_path, size=512)
        clean_mask = make_object_mask_from_white_bg(clean_img_full)
        clean_dino = dino_embed(clean_img_full)

        for intensity in INTENSITIES:
            pred_path = leaf / cfg["pred_template"].format(intensity=intensity)
            gt_path = leaf / f"gt_intensity_{intensity:.1f}.png"

            if not pred_path.exists() or not gt_path.exists():
                continue

            pred_img_full = load_rgb(pred_path, size=512)
            gt_img_full = load_rgb(gt_path, size=512)

            pred_dino = dino_embed(pred_img_full)
            gt_dino = dino_embed(gt_img_full)

            dino_clean_pred = F.cosine_similarity(
                clean_dino.unsqueeze(0),
                pred_dino.unsqueeze(0),
                dim=1,
            ).item()

            dino_pred_gt = F.cosine_similarity(
                pred_dino.unsqueeze(0),
                gt_dino.unsqueeze(0),
                dim=1,
            ).item()

            dino_clean_gt = F.cosine_similarity(
                clean_dino.unsqueeze(0),
                gt_dino.unsqueeze(0),
                dim=1,
            ).item()

            lpips_clean_pred = lpips_distance(clean_img_full, pred_img_full)
            lpips_pred_gt = lpips_distance(pred_img_full, gt_img_full)
            lpips_clean_gt = lpips_distance(clean_img_full, gt_img_full)

            lab_drift_clean_pred = masked_lab_color_drift(clean_img_full, pred_img_full, clean_mask)
            lab_drift_pred_gt = masked_lab_color_drift(pred_img_full, gt_img_full, clean_mask)
            lab_drift_clean_gt = masked_lab_color_drift(clean_img_full, gt_img_full, clean_mask)

            rgb_drift_clean_pred = masked_rgb_mean_drift(clean_img_full, pred_img_full, clean_mask)
            rgb_drift_pred_gt = masked_rgb_mean_drift(pred_img_full, gt_img_full, clean_mask)

            rows.append({
                "task": task,
                "method": method,
                "object": obj,
                "view": view,
                "hdri": hdri,
                "intensity": intensity,

                "dino_clean_pred": round(dino_clean_pred, 6),
                "lpips_clean_pred": round(lpips_clean_pred, 6),
                "lab_drift_clean_pred": round(lab_drift_clean_pred, 6),
                "rgb_drift_clean_pred": round(rgb_drift_clean_pred, 6),

                "dino_pred_gt": round(dino_pred_gt, 6),
                "lpips_pred_gt": round(lpips_pred_gt, 6),
                "lab_drift_pred_gt": round(lab_drift_pred_gt, 6),
                "rgb_drift_pred_gt": round(rgb_drift_pred_gt, 6),

                "dino_clean_gt": round(dino_clean_gt, 6),
                "lpips_clean_gt": round(lpips_clean_gt, 6),
                "lab_drift_clean_gt": round(lab_drift_clean_gt, 6),
            })

        if (leaf_idx + 1) % 8 == 0 or (leaf_idx + 1) == len(leaf_dirs):
            print(f"  processed leaf folders: {leaf_idx + 1}/{len(leaf_dirs)}")

    print(f"Total rows for {method}: {len(rows)}")
    return rows


def summarize(rows):
    summary = []

    methods = sorted(set(r["method"] for r in rows))

    for method in methods:
        method_rows = [r for r in rows if r["method"] == method]

        for intensity in INTENSITIES:
            subset = [r for r in method_rows if r["intensity"] == intensity]

            if not subset:
                continue

            def mean(key):
                vals = [r[key] for r in subset if not math.isnan(float(r[key]))]
                return float(np.mean(vals)) if vals else float("nan")

            summary.append({
                "task": "scratch",
                "method": method,
                "intensity": intensity,
                "n": len(subset),

                "dino_clean_pred_mean": round(mean("dino_clean_pred"), 6),
                "lpips_clean_pred_mean": round(mean("lpips_clean_pred"), 6),
                "lab_drift_clean_pred_mean": round(mean("lab_drift_clean_pred"), 6),
                "rgb_drift_clean_pred_mean": round(mean("rgb_drift_clean_pred"), 6),

                "dino_pred_gt_mean": round(mean("dino_pred_gt"), 6),
                "lpips_pred_gt_mean": round(mean("lpips_pred_gt"), 6),
                "lab_drift_pred_gt_mean": round(mean("lab_drift_pred_gt"), 6),
                "rgb_drift_pred_gt_mean": round(mean("rgb_drift_pred_gt"), 6),

                "dino_clean_gt_mean": round(mean("dino_clean_gt"), 6),
                "lpips_clean_gt_mean": round(mean("lpips_clean_gt"), 6),
                "lab_drift_clean_gt_mean": round(mean("lab_drift_clean_gt"), 6),
            })

    return summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    for cfg in METHODS:
        all_rows.extend(evaluate_method(cfg))

    if not all_rows:
        raise RuntimeError("No rows computed.")

    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary_rows = summarize(all_rows)

    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSaved full results:")
    print(RESULTS_CSV)
    print("\nSaved summary:")
    print(SUMMARY_CSV)


if __name__ == "__main__":
    main()
