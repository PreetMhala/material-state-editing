import os
import sys
sys.path.insert(0, "/home/pmhala/marble")

import torch
from PIL import Image
from pathlib import Path
from rembg import new_session, remove
from marble import setup_pipeline, run_parametric_control
from parametric_control_mlp import control_mlp

DATASET_ROOT = Path("/home/pmhala/rust_dataset_marble")
OUTPUT_ROOT = Path("/home/pmhala/marble/test_rust_reg_output_all_views")
WEIGHTS_PATH = Path("/home/pmhala/marble/model_weights/rust_reg.pt")

DEVICE = "cuda"
DTYPE = torch.float16
SEED = 42
NUM_STEPS = 30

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

print("Loading pipeline...")
ip_model = setup_pipeline(device=DEVICE, dtype=DTYPE)
ip_model.pipe.enable_model_cpu_offload()

print("Loading rust regularized MLP...")
rust_mlp = control_mlp(1024)
rust_mlp.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
rust_mlp = rust_mlp.to(DEVICE, dtype=DTYPE).eval()
print("Loaded rust regularized MLP successfully")

print("Loading rembg session...")
rembg_session = new_session()


def load_masked(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img_nbg = remove(img, session=rembg_session)
    white = Image.new("RGBA", img_nbg.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, img_nbg).convert("RGB")


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    total_predictions = (
        len(TEST_OBJECTS)
        * len(TEST_VIEWS)
        * len(TEST_HDRIS)
        * len(TEST_STRENGTHS)
    )

    print(f"Total predicted rust-reg images expected: {total_predictions}")

    done = 0

    for obj in TEST_OBJECTS:
        for view in TEST_VIEWS:
            for hdri in TEST_HDRIS:
                leaf = DATASET_ROOT / obj / view / hdri
                clean_path = leaf / "intensity_0.0.png"

                if not clean_path.exists():
                    print(f"Skipping missing clean image: {clean_path}")
                    continue

                print(f"\nObject: {obj} | {view} | {hdri}")
                print(f"Input: {clean_path}")

                out_dir = OUTPUT_ROOT / obj / view / hdri
                out_dir.mkdir(parents=True, exist_ok=True)

                target_image = load_masked(clean_path)
                target_image.save(out_dir / "reference_clean.png")

                for intensity in TEST_STRENGTHS:
                    gt_path = leaf / f"intensity_{intensity:.1f}.png"
                    if gt_path.exists():
                        load_masked(gt_path).save(
                            out_dir / f"gt_intensity_{intensity:.1f}.png"
                        )

                for strength in TEST_STRENGTHS:
                    out_path = out_dir / f"predicted_rust_reg_{strength:.1f}.png"

                    if out_path.exists():
                        print(f"  skip exists: {out_path}")
                        done += 1
                        continue

                    print(
                        f"  Predicting rust-reg strength={strength:.1f} "
                        f"({done + 1}/{total_predictions})...",
                        flush=True,
                    )

                    result = run_parametric_control(
                        ip_model,
                        target_image,
                        edit_mlps={rust_mlp: strength},
                        num_inference_steps=NUM_STEPS,
                        seed=SEED,
                    )

                    result.save(out_path)
                    print(f"    saved: {out_path}")
                    done += 1

    print(f"\nAll outputs saved to: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
