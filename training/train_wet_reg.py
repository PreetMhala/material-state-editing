import os
import sys
sys.path.insert(0, "/home/pmhala/marble")

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from parametric_control_mlp import control_mlp

# ============================================================
# CONFIG
# ============================================================

EMBEDDINGS_FILE = "/home/pmhala/marble/train_wet_reg/embeddings.pt"
OUTPUT_WEIGHTS = "/home/pmhala/marble/model_weights/wet_reg.pt"
LOG_FILE = "/home/pmhala/marble/train_wet_reg/training_log.txt"

DEVICE = "cuda"
EMBEDDING_DIM = 1024
BATCH_SIZE = 16
EPOCHS = 250
LR = 7e-4

TRAIN_OBJECTS = {
    "010_Shield_Prop",
    "011_Shield",
    "014_Shield",
    "017_Shield",
    "018_Medieval_Shield",
    "019_Templar_Shield",
    "022_Roman_Lug_Handled_Jar",
    "0083fa5f10a442408e0f3f88df19c8ad",
    "023e632efc7449338e1d5c56e220cab1",
}

TEST_OBJECTS = {
    "037_Jarra_Chuquibamba",
    "02d9cd99adae48ba9119adbf01003b97",
    "33e7becc10f748999a2bff85aee1ed7a",
}

INTENSITIES = [0.2, 0.4, 0.6, 0.8, 1.0]

# Loss weights.
# Baseline effectively used: MSE + 0.1*cos
# This experiment keeps same architecture but adds calibration constraints.
LAMBDA_COS = 0.25
LAMBDA_MAG = 0.20
LAMBDA_RATIO = 0.10
LAMBDA_MONO = 0.05
LAMBDA_LOW_INTENSITY = 0.15

# ============================================================


class WetGroupedDataset(Dataset):
    """
    One sample = one object/view/HDRI group.

    Each group contains:
      clean embedding at intensity_0.0
      target offsets for 0.2, 0.4, 0.6, 0.8, 1.0

    Grouped samples allow monotonic loss across intensities.
    """

    def __init__(self, embeddings: dict, allowed_objects: set):
        groups = {}

        for key, emb in embeddings.items():
            parts = Path(key).parts

            # Expected:
            # object/view_N/hdri_name/intensity_X.png
            if len(parts) != 4:
                continue

            obj_name = parts[0]
            filename = parts[3]

            if obj_name not in allowed_objects:
                continue

            if not filename.startswith("intensity_") or not filename.endswith(".png"):
                continue

            try:
                intensity = float(
                    filename.replace("intensity_", "").replace(".png", "")
                )
            except ValueError:
                continue

            group_key = str(Path(key).parent)
            groups.setdefault(group_key, {})[intensity] = emb.float()

        self.samples = []
        missing_clean = 0
        incomplete = 0

        for group_key, mp in groups.items():
            if 0.0 not in mp:
                missing_clean += 1
                continue

            if not all(x in mp for x in INTENSITIES):
                incomplete += 1
                continue

            clean = mp[0.0]
            targets = torch.stack([mp[x] - clean for x in INTENSITIES], dim=0)

            self.samples.append((clean, targets))

        print(f"  Leaf folders found: {len(groups)}")
        print(f"  Missing clean groups: {missing_clean}")
        print(f"  Incomplete groups skipped: {incomplete}")
        print(f"  Training groups: {len(self.samples)}")
        print(f"  Effective training pairs: {len(self.samples) * len(INTENSITIES)}")

        if len(self.samples) == 0:
            raise RuntimeError("No training groups built. Check paths/object names.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def monotonic_loss(pred_offsets):
    """
    Penalize non-monotonic predicted offset magnitude.

    pred_offsets: [B, 5, D]
    Expected:
      ||pred_0.2|| <= ||pred_0.4|| <= ... <= ||pred_1.0||
    """
    norms = pred_offsets.norm(dim=2)
    diffs = norms[:, :-1] - norms[:, 1:]
    return F.relu(diffs + 0.01).mean()


def low_intensity_overedit_loss(pred_offsets, target_offsets):
    """
    Explicitly penalize over-editing at intensity 0.2.

    This directly targets the baseline failure:
      wet 0.2 ratio was around 3.37.
    """
    pred_low = pred_offsets[:, 0, :]
    target_low = target_offsets[:, 0, :]

    pred_norm = pred_low.norm(dim=1)
    target_norm = target_low.norm(dim=1)

    # Only penalize when predicted norm exceeds GT norm.
    return F.relu(pred_norm - target_norm).mean()


def ratio_loss(pred_flat, target_flat):
    """
    Encourage predicted offset norm to match GT offset norm.
    """
    pred_norm = pred_flat.norm(dim=1)
    target_norm = target_flat.norm(dim=1)

    ratio = pred_norm / (target_norm + 1e-6)
    return F.smooth_l1_loss(ratio, torch.ones_like(ratio))


def train():
    print("Loading embeddings...")
    embeddings = torch.load(EMBEDDINGS_FILE, weights_only=True)
    print(f"  Total embeddings in file: {len(embeddings)}")

    print("\nTrain objects:")
    for obj in sorted(TRAIN_OBJECTS):
        print(f"  - {obj}")

    print("\nHeld-out test objects:")
    for obj in sorted(TEST_OBJECTS):
        print(f"  - {obj}")

    print("\nBuilding grouped dataset...")
    dataset = WetGroupedDataset(embeddings, TRAIN_OBJECTS)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    model = control_mlp(EMBEDDING_DIM).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=1e-5,
    )

    strengths = torch.tensor(INTENSITIES, dtype=torch.float32, device=DEVICE)

    best_loss = float("inf")
    os.makedirs(os.path.dirname(OUTPUT_WEIGHTS), exist_ok=True)
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

    log_lines = []

    print(f"\nTraining wet regularized MLP for {EPOCHS} epochs...\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()

        total_loss = 0.0
        total_mse = 0.0
        total_cos = 0.0
        total_mag = 0.0
        total_ratio = 0.0
        total_mono = 0.0
        total_low = 0.0

        for clean, targets in loader:
            clean = clean.to(DEVICE)
            targets = targets.to(DEVICE)  # [B, 5, 1024]

            B = clean.shape[0]

            clean_rep = clean.unsqueeze(1).repeat(1, len(INTENSITIES), 1)
            clean_flat = clean_rep.reshape(B * len(INTENSITIES), EMBEDDING_DIM)

            strength_flat = strengths.unsqueeze(0).repeat(B, 1).reshape(-1)
            target_flat = targets.reshape(B * len(INTENSITIES), EMBEDDING_DIM)

            pred_flat = model(clean_flat, strength_flat)
            pred = pred_flat.reshape(B, len(INTENSITIES), EMBEDDING_DIM)

            mse = F.mse_loss(pred_flat, target_flat)

            cos = (1.0 - F.cosine_similarity(pred_flat, target_flat, dim=1)).mean()

            pred_norm = pred_flat.norm(dim=1)
            target_norm = target_flat.norm(dim=1)
            mag = F.smooth_l1_loss(pred_norm, target_norm)

            ratio = ratio_loss(pred_flat, target_flat)
            mono = monotonic_loss(pred)
            low = low_intensity_overedit_loss(pred, targets)

            loss = (
                mse
                + LAMBDA_COS * cos
                + LAMBDA_MAG * mag
                + LAMBDA_RATIO * ratio
                + LAMBDA_MONO * mono
                + LAMBDA_LOW_INTENSITY * low
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_mse += mse.item()
            total_cos += cos.item()
            total_mag += mag.item()
            total_ratio += ratio.item()
            total_mono += mono.item()
            total_low += low.item()

        scheduler.step()

        n = len(loader)
        avg_loss = total_loss / n
        avg_mse = total_mse / n
        avg_cos = total_cos / n
        avg_mag = total_mag / n
        avg_ratio = total_ratio / n
        avg_mono = total_mono / n
        avg_low = total_low / n

        saved = ""
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), OUTPUT_WEIGHTS)
            saved = " <- saved"

        if epoch == 1 or epoch % 10 == 0:
            line = (
                f"Epoch {epoch:>3}/{EPOCHS}  "
                f"loss={avg_loss:.6f}  "
                f"mse={avg_mse:.6f}  "
                f"cos={avg_cos:.6f}  "
                f"mag={avg_mag:.6f}  "
                f"ratio={avg_ratio:.6f}  "
                f"mono={avg_mono:.6f}  "
                f"low={avg_low:.6f}  "
                f"best={best_loss:.6f}  "
                f"lr={scheduler.get_last_lr()[0]:.2e}"
                f"{saved}"
            )
            print(line)
            log_lines.append(line)

    with open(LOG_FILE, "w") as f:
        f.write("\n".join(log_lines))

    print("\nTraining done.")
    print(f"Best loss: {best_loss:.6f}")
    print(f"Weights saved to: {OUTPUT_WEIGHTS}")
    print(f"Log saved to: {LOG_FILE}")


if __name__ == "__main__":
    train()
