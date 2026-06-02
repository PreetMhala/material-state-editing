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

EMBEDDINGS_FILE = "/home/pmhala/marble/train_scratch/embeddings.pt"
OUTPUT_WEIGHTS = "/home/pmhala/marble/model_weights/scratch.pt"
LOG_FILE = "/home/pmhala/marble/train_scratch/training_log.txt"

DEVICE = "cuda"
EMBEDDING_DIM = 1024
BATCH_SIZE = 32
EPOCHS = 200
LR = 1e-3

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

INTENSITIES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

# ============================================================


class ScratchDataset(Dataset):
    def __init__(self, embeddings: dict, allowed_objects: set):
        self.samples = []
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
            groups.setdefault(group_key, {})[intensity] = emb

        missing_clean = 0
        incomplete_groups = 0

        for group_key, intensity_map in groups.items():
            if 0.0 not in intensity_map:
                missing_clean += 1
                continue

            clean_emb = intensity_map[0.0]

            available_nonzero = [
                x for x in INTENSITIES
                if x != 0.0 and x in intensity_map
            ]

            if len(available_nonzero) < 5:
                incomplete_groups += 1

            for intensity in available_nonzero:
                scratch_emb = intensity_map[intensity]
                target_offset = scratch_emb - clean_emb

                self.samples.append(
                    (
                        clean_emb.float(),
                        torch.tensor(intensity, dtype=torch.float32),
                        target_offset.float(),
                    )
                )

        print(f"  Leaf folders found: {len(groups)}")
        print(f"  Missing clean groups: {missing_clean}")
        print(f"  Incomplete groups: {incomplete_groups}")
        print(f"  Training pairs: {len(self.samples)}")

        if len(self.samples) == 0:
            raise RuntimeError("No training samples built. Check object names and paths.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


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

    print("\nBuilding training dataset...")
    dataset = ScratchDataset(embeddings, TRAIN_OBJECTS)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    model = control_mlp(EMBEDDING_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=1e-5,
    )

    best_loss = float("inf")
    os.makedirs(os.path.dirname(OUTPUT_WEIGHTS), exist_ok=True)
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

    log_lines = []

    print(f"\nTraining for {EPOCHS} epochs...\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()

        total_mse = 0.0
        total_cos = 0.0
        total_loss = 0.0

        for clean_emb, strength, target_offset in loader:
            clean_emb = clean_emb.to(DEVICE)
            strength = strength.to(DEVICE)
            target_offset = target_offset.to(DEVICE)

            pred_offset = model(clean_emb, strength)

            mse_loss = F.mse_loss(pred_offset, target_offset)
            cos_loss = (1.0 - F.cosine_similarity(pred_offset, target_offset)).mean()
            loss = mse_loss + 0.1 * cos_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_mse += mse_loss.item()
            total_cos += cos_loss.item()
            total_loss += loss.item()

        scheduler.step()

        n = len(loader)
        avg_loss = total_loss / n
        avg_mse = total_mse / n
        avg_cos = total_cos / n

        saved = ""
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), OUTPUT_WEIGHTS)
            saved = " <- saved"

        if epoch % 10 == 0 or epoch == 1:
            line = (
                f"Epoch {epoch:>3}/{EPOCHS}  "
                f"loss={avg_loss:.6f}  "
                f"mse={avg_mse:.6f}  "
                f"cos={avg_cos:.6f}  "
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
