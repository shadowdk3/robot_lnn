
from pathlib import Path
import csv

import numpy as np
import torch

from model import load_model
from train import TrainConfig

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = ROOT / "record_data" / "test"

CHECKPOINT = (
    ROOT
    / "runs"
    / "run_20261228_122056"
    / "cfc_autoncp_best.pt"
)

OUTPUT_DIR = ROOT / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Load model
# --------------------------------------------------

model, cfg = load_model(CHECKPOINT, DEVICE)

if isinstance(cfg, dict):
    seq_len = int(cfg.get("seq_len", 20))
    in_features = int(cfg.get("in_features", 32))
    out_features = int(cfg.get("out_features", 2))
else:
    seq_len = int(getattr(cfg, "seq_len", 20))
    in_features = int(getattr(cfg, "in_features", 32))
    out_features = int(getattr(cfg, "out_features", 2))

print(f"Device: {DEVICE}")
print(f"Sequence length: {seq_len}")
print(f"Input features: {in_features}")
print(f"Output features: {out_features}")


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    error = y_pred - y_true

    mae = np.mean(np.abs(error), axis=0)
    rmse = np.sqrt(np.mean(error ** 2, axis=0))

    return mae, rmse


# --------------------------------------------------
# Evaluate one episode
# --------------------------------------------------

def evaluate_episode(npz_path):

    data = np.load(npz_path)

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.float32)

    if X.ndim != 2 or X.shape[1] != in_features:
        raise ValueError(f"Invalid X shape: {X.shape}")

    if y.ndim != 2 or y.shape[1] != out_features:
        raise ValueError(f"Invalid y shape: {y.shape}")

    if len(X) != len(y):
        raise ValueError("X and y length mismatch")

    if len(X) < seq_len:
        print(f"Skip {npz_path.name}: insufficient samples")
        return None

    predictions = []
    targets = []
    sample_indices = []

    model.eval()

    with torch.inference_mode():

        for end_idx in range(seq_len - 1, len(X)):

            start_idx = end_idx - seq_len + 1

            # Build one input sequence
            x_window = X[start_idx:end_idx + 1]

            x_tensor = torch.from_numpy(x_window)
            x_tensor = x_tensor.unsqueeze(0).to(DEVICE)

            # Reset hidden state for each window,
            # matching the training window approach.
            pred_seq, _ = model(x_tensor, hx=None)

            # Use the final timestep prediction
            pred = pred_seq[0, -1].cpu().numpy()

            predictions.append(pred)
            targets.append(y[end_idx])
            sample_indices.append(end_idx)

    y_pred = np.asarray(predictions, dtype=np.float32)
    y_true = np.asarray(targets, dtype=np.float32)

    mae, rmse = calculate_metrics(y_true, y_pred)

    print(f"\n{npz_path.name}")
    print(f"  Evaluated samples: {len(y_true)}")
    print(f"  cmd_v MAE : {mae[0]:.4f}")
    print(f"  cmd_w MAE : {mae[1]:.4f}")
    print(f"  cmd_v RMSE: {rmse[0]:.4f}")
    print(f"  cmd_w RMSE: {rmse[1]:.4f}")

    return {
        "episode": npz_path.stem,
        "indices": sample_indices,
        "y_true": y_true,
        "y_pred": y_pred,
        "mae": mae,
        "rmse": rmse,
    }


# --------------------------------------------------
# Evaluate all test episodes
# --------------------------------------------------

all_results = []

for npz_path in sorted(TEST_DIR.glob("*.npz")):

    result = evaluate_episode(npz_path)

    if result is not None:
        all_results.append(result)


if not all_results:
    raise RuntimeError("No valid test episodes found.")


# --------------------------------------------------
# Overall metrics
# --------------------------------------------------

all_true = np.concatenate(
    [r["y_true"] for r in all_results],
    axis=0
)

all_pred = np.concatenate(
    [r["y_pred"] for r in all_results],
    axis=0
)

overall_mae, overall_rmse = calculate_metrics(
    all_true,
    all_pred
)

print("\n========== Overall Test Results ==========")
print(f"Total evaluated samples: {len(all_true)}")
print(f"cmd_v MAE : {overall_mae[0]:.4f}")
print(f"cmd_w MAE : {overall_mae[1]:.4f}")
print(f"cmd_v RMSE: {overall_rmse[0]:.4f}")
print(f"cmd_w RMSE: {overall_rmse[1]:.4f}")


# --------------------------------------------------
# Save predictions
# --------------------------------------------------

csv_path = OUTPUT_DIR / "test_predictions.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "episode",
        "sample_index",
        "true_v",
        "pred_v",
        "true_w",
        "pred_w",
        "error_v",
        "error_w",
    ])

    for result in all_results:

        for i, (true, pred) in enumerate(
            zip(result["y_true"], result["y_pred"])
        ):

            writer.writerow([
                result["episode"],
                result["indices"][i],
                true[0],
                pred[0],
                true[1],
                pred[1],
                pred[0] - true[0],
                pred[1] - true[1],
            ])

print(f"\nPredictions saved to: {csv_path}")
