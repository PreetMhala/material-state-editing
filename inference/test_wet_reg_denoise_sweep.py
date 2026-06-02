import os
import sys
sys.path.insert(0, "/home/pmhala/marble")

import torch
from PIL import Image
from pathlib import Path
from rembg import new_session, remove

from marble import (
    setup_pipeline,
    get_dpt_model,
    run_dpt_depth,
    prepare_mask,
    prepare_init_image,
)

from parametric_control_mlp import control_mlp

# ============================================================
# CONFIG
# ============================================================

DATASET_ROOT = Path("/home/pmhala/wet_dataset_marble_fixed")
WEIGHTS_PATH = Path("/home/pmhala/marble/model_weights/wet_reg.pt")

DEVICE = "cuda"
DTYPE = torch.float16
SEED = 42
NUM_STEPS = 30

# This is the new experimental variable.
# MARBLE baseline uses strength=1.0.
DENOISE_STRENGTHS = [0.85, 0.70, 0.55]

TEST_OBJECTS = [
    "037_Jarra_Chuquibamba",
    "02d9cd99adae48ba9119adbf01003b97",
    "33e7becc10f748999a2bff85aee1ed7a",
]

TEST_VIEWS = ["view_0", "view_1", "view_2", "view_3"]

TEST_HDRIS = [
    "ferndale_studio_01_4k",
    "ferndale_studio_08_4k",
    "qwantani_dusk_2_puresky_4k",
    "qwantani_noon_puresky_4k",
]

TEST_STRENGTHS = [0.2, 0.4, 0.6, 0.8, 1.0]

# ============================================================

print("Loading pipeline...")
ip_model = setup_pipeline(device=DEVICE, dtype=DTYPE)
ip_model.pipe.enable_model_cpu_offload()

print("Loading wet regularized MLP...")
wet_mlp = control_mlp(1024)
wet_mlp.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
wet_mlp = wet_mlp.to(DEVICE, dtype=DTYPE).eval()
print("Loaded wet regularized MLP successfully")

print("Loading rembg session...")
rembg_session = new_session()

print("Loading DPT model once...")
dpt_model, dpt_processor = get_dpt_model()


def load_masked(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img_nbg = remove(img, session=rembg_session)
    white = Image.new("RGBA", img_nbg.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, img_nbg).convert("RGB")


def run_parametric_control_with_denoise(
    ip_model,
    target_image: Image.Image,
    edit_mlps: dict,
    denoise_strength: float,
    num_inference_steps: int = 30,
    seed: int = 42,
) -> Image.Image:
    """
    Same as marble.run_parametric_control(), but exposes the img2img strength.

    Original marble.py hardcodes:
        strength=1.0

    This experiment tests lower strength values to preserve object identity,
    paint, color, and texture better.
    """

    depth_map = run_dpt_depth(target_image, dpt_model, dpt_processor)
    mask = prepare_mask(target_image)
    init_img = prepare_init_image(target_image, mask)

    images = ip_model.generate_parametric_edits(
        target_image,
        image=init_img,
        control_image=depth_map,
        mask_image=mask,
        controlnet_conditioning_scale=1.0,
        num_samples=1,
        num_inference_steps=num_inference_steps,
        seed=seed,
        edit_mlps=edit_mlps,
        strength=denoise_strength,
    )

    return images[0]


def run_for_denoise(denoise_strength: float):
    output_root = Path(
        f"/home/pmhala/marble/test_wet_reg_denoise_{denoise_strength:.2f}_output_all_views"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    total_predictions = (
        len(TEST_OBJECTS)
        * len(TEST_VIEWS)
        * len(TEST_HDRIS)
        * len(TEST_STRENGTHS)
    )

    print("\n" + "=" * 100)
    print("Running wet_reg denoise sweep inference")
    print(f"Denoise strength: {denoise_strength:.2f}")
    print(f"Output: {output_root}")
    print(f"Expected predictions: {total_predictions}")
    print("=" * 100)

    done = 0

    for obj in TEST_OBJECTS:
        for view in TEST_VIEWS:
            for hdri in TEST_HDRIS:
                leaf = DATASET_ROOT / obj / view / hdri
                clean_path = leaf / "intensity_0.0.png"

                if not clean_path.exists():
                    print(f"Skipping missing clean image: {clean_path}")
                    continue

                out_dir = output_root / obj / view / hdri
                out_dir.mkdir(parents=True, exist_ok=True)

                target_image = load_masked(clean_path)
                target_image.save(out_dir / "reference_clean.png")

                # Save GT images for evaluation.
                for intensity in TEST_STRENGTHS:
                    gt_path = leaf / f"intensity_{intensity:.1f}.png"
                    if gt_path.exists():
                        load_masked(gt_path).save(
                            out_dir / f"gt_intensity_{intensity:.1f}.png"
                        )

                for strength in TEST_STRENGTHS:
                    out_path = out_dir / (
                        f"predicted_wet_reg_denoise_{denoise_strength:.2f}_{strength:.1f}.png"
                    )

                    if out_path.exists():
                        print(f"  skip exists: {out_path}")
                        done += 1
                        continue

                    print(
                        f"  denoise={denoise_strength:.2f} | wet_strength={strength:.1f} "
                        f"({done + 1}/{total_predictions})",
                        flush=True,
                    )

                    result = run_parametric_control_with_denoise(
                        ip_model=ip_model,
                        target_image=target_image,
                        edit_mlps={wet_mlp: strength},
                        denoise_strength=denoise_strength,
                        num_inference_steps=NUM_STEPS,
                        seed=SEED,
                    )

                    result.save(out_path)
                    done += 1

    print(f"\nDone denoise={denoise_strength:.2f}")
    print(f"Saved to: {output_root}")


def main():
    for denoise_strength in DENOISE_STRENGTHS:
        run_for_denoise(denoise_strength)


if __name__ == "__main__":
    main()
