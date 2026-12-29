"""
1. Safer control targets (SmoothL1Loss + cmd_weights in compute_loss): 

Huber/Smooth L1 resists outlier spikes in recorded teleop data, and weighting cmd_w slightly 
higher (1.2) reflects that heading/yaw errors usually destabilize navigation faster than small 
speed errors.

2. Smoother robot motion (smoothness_weight): 
Penalizing squared step-to-step command jumps encourages actuator-friendly trajectories,
while disabling it during validation keeps val_loss an honest accuracy check.

3. Stable recurrent updates (run_epoch + grad_clip + CosineAnnealingLR): 
Gradient clipping guards against exploding gradients in sequence models, and cosine annealing 
lets the controller settle cleanly into lower-error minima.

The training script:
- Loads training and validation episodes.
- Creates consecutive time-window datasets.
- Validates model input and output dimensions.
- Trains the CfC + AutoNCP model.
- Saves the best model checkpoint.
- Exports training metrics, configuration, and loss curves.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.dataset import EpisodeWindowDataset
from scripts.model import ObstacleCfCModel

import argparse
import json

from datetime import datetime

@dataclass
class TrainConfig:
    """Stores default training, model, and dataset configuration."""
    seed: int = 42                                          # Controls random number generation for reproducibility.
    seq_len: int = 20                                       # Number of consecutive timesteps in each training window.
    stride: int = 1                                         # Number of timesteps to move when generating the next window.
    batch_size: int = 32                                    # Number of training windows processed in one batch.
    epochs: int = 25                                        # Total number of complete training passes.
    lr: float = 1e-3                                        # Initial learning rate for the optimizer.
    min_lr: float = 1e-5                                    # Minimum learning rate used by cosine annealing.
    weight_decay: float = 1e-4                              # AdamW weight decay for regularization.
    grad_clip: float = 1.0                                  # Maximum gradient norm to reduce exploding gradients
    smooth_l1_beta: float = 0.1                             # Transition threshold between quadratic and linear SmoothL1 loss.
    smoothness_weight: float = 0.01                         # set > 0 (e.g., 0.02) to penalize jerky step changes
    cmd_weights: tuple[float, float] = (1.0, 1.2)           # Relative weights for linear and angular velocity.
    val_episodes: int = 1                                   # Number of final episodes reserved for validation when no split exists.
    in_features: int = 32                                   # Number of input features provided to the model.
    out_features: int = 2                                   # Number of predicted commands: linear and angular velocity.
    cfc_units: int = 32                                     # Number of internal CfC network units.
    cfc_output_units: int = 4                               # Number of output neurons in the AutoNCP wiring.
    cfc_sparsity: float = 0.5                               # Sparsity setting for the AutoNCP network.
    record_dir: Path = SCRIPTS_DIR.parent / "record_data"   # Root directory containing recorded episodes.
    out_dir: Path = SCRIPTS_DIR.parent / "runs"             # Directory for saving training results.


def save_loss_curve(history: list[dict[str, float]], out_path: Path) -> None:
    """
    Generates a 2-panel Matplotlib figure (loss_curve.png) showing train vs. 
    validation loss on top and validation cmd_v / cmd_w MAE on the bottom.
    """
    epochs = np.arange(1, len(history) + 1)
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(epochs, tr_loss, label="Train Loss")
    axes[0].plot(epochs, va_loss, label="Val Loss")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("CfC + AutoNCP Training & Validation")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [h["val_v_mae"] for h in history], label="Val cmd_v MAE (m/s)")
    axes[1].plot(epochs, [h["val_w_mae"] for h in history], label="Val cmd_w MAE (rad/s)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_cmd_mae(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """Return mean absolute error for cmd_v (col 0) and cmd_w (col 1)."""
    # Average absolute error over batch and time dimensions
    err = torch.abs(pred - target).mean(dim=(0, 1))
    # Convert cmd_v and cmd_w MAEs to Python floats
    return float(err[0].item()), float(err[1].item())


def compute_loss(
    pred_win: torch.Tensor,
    y_win: torch.Tensor,
    criterion: nn.Module,
    cmd_weights: tuple[float, float] = (1.0, 1.0),
    smoothness_weight: float = 0.0,
) -> torch.Tensor:
    """
    Evaluates unreduced SmoothL1Loss, applies per-command weights (cmd_v, cmd_w), averages, 
    and optionally adds a squared first-difference smoothness penalty across consecutive 
    timesteps.
    """
    # Compute unreduced per-element loss with shape [B, T, 2]
    per_elem = criterion(pred_win, y_win)
    # Move weights to target device/dtype
    w_tensor = torch.tensor(cmd_weights, device=pred_win.device, dtype=pred_win.dtype)
    # Apply command weights and average across all elements
    loss = (per_elem * w_tensor).mean()

    # Add temporal smoothness term only for multi-step windows
    if smoothness_weight > 0.0 and pred_win.shape[1] > 1:
        # First-order temporal differences along window axis
        diff = pred_win[:, 1:, :] - pred_win[:, :-1, :]
        # Penalize squared step-to-step command jumps
        loss = loss + smoothness_weight * torch.mean(diff * diff)
    return loss


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
    cmd_weights: tuple[float, float] = (1.0, 1.0),
    smoothness_weight: float = 0.0,
) -> dict[str, float]:
    """
    Runs one full pass over a DataLoader. When optimizer is provided, trains with gradient 
    clipping and smoothness regularization; when None, evaluates without gradients or smoothness 
    penalty. Returns sample-weighted mean loss, v_mae, and w_mae.
    """
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0  # Accumulate sample-weighted loss
    total_v_mae = 0.0  # Accumulate sample-weighted cmd_v MAE
    total_w_mae = 0.0  # Accumulate sample-weighted cmd_w MAE
    total_samples = 0  # Track total window count seen in the epoch

    for batch in loader:
        x_win, y_win = batch[0].to(device), batch[1].to(device)
        batch_size = x_win.shape[0] # Current batch size (may be smaller on final partial batch)

        if is_train: # Clear stale gradients before forward/backward pass
            optimizer.zero_grad()

        # Disable autograd graph construction during validation
        with torch.set_grad_enabled(is_train):
            pred_win, _ = model(x_win)
            loss = compute_loss(
                pred_win,
                y_win,
                criterion,
                cmd_weights=cmd_weights,
                smoothness_weight=smoothness_weight if is_train else 0.0,   # Only regularize smoothness during training
            )

            # Backpropagate, clip gradients, and update weights
            if is_train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

        v_mae, w_mae = compute_cmd_mae(pred_win.detach(), y_win)
        total_loss += float(loss.item()) * batch_size
        total_v_mae += v_mae * batch_size
        total_w_mae += w_mae * batch_size
        total_samples += batch_size

    # Guard against division by zero on empty loaders
    denom = max(1, total_samples)
    
    return {
        "loss": total_loss / denom,  # Mean loss per sample
        "v_mae": total_v_mae / denom,  # Mean cmd_v MAE per sample
        "w_mae": total_w_mae / denom,  # Mean cmd_w MAE per sample
    }

def parse_args() -> argparse.Namespace:
    """
    Reads command-line overrides 
    (--epochs, --batch-size, --lr, --smoothness-weight, --val-episodes, --record-dir, --out-dir), 
    falling back to TrainConfig defaults.
    """
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train CfC + AutoNCP controller.")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--smoothness-weight", type=float, default=defaults.smoothness_weight)
    parser.add_argument("--val-episodes", type=int, default=defaults.val_episodes)
    parser.add_argument("--record-dir", type=Path, default=defaults.record_dir)
    parser.add_argument("--out-dir", type=Path, default=defaults.out_dir)
    return parser.parse_args()

def _collect_npz_episodes(directory: Path) -> list[Path]:
    """
    Returns a sorted list of *.npz episode paths in directory, 
    or [] if the directory does not exist.
    """
    # Return empty list if path is missing or not a directory
    if not directory.exists() or not directory.is_dir():
        return []
    # Return deterministically ordered episode file paths
    return sorted(directory.glob("*.npz"))

def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        smoothness_weight=args.smoothness_weight,
        val_episodes=args.val_episodes,
        record_dir=args.record_dir,
        out_dir=args.out_dir,
    )

    # Validates the training parameters before creating datasets or the model.
    if cfg.epochs < 1:
        raise ValueError("epochs must be >= 1")

    if cfg.batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    if cfg.lr <= 0:
        raise ValueError("lr must be > 0")

    if cfg.min_lr < 0 or cfg.min_lr > cfg.lr:
        raise ValueError("min_lr must be between 0 and lr")

    if cfg.grad_clip <= 0:
        raise ValueError("grad_clip must be > 0")

    np.random.seed(cfg.seed)        # Seed NumPy RNG
    torch.manual_seed(cfg.seed)     # Seed PyTorch CPU RNG
    if torch.cuda.is_available():   # Seed all CUDA GPUs if available
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_subdir = cfg.record_dir / "train" 
    val_subdir = cfg.record_dir / "val"
    
    if train_subdir.is_dir() and val_subdir.is_dir():           # Use explicit train/val split if both directories exist
        train_paths = _collect_npz_episodes(train_subdir)
        val_paths = _collect_npz_episodes(val_subdir)
        if not train_paths or not val_paths:
            raise ValueError(
                f"Expected non-empty .npz episodes in both {train_subdir} ({len(train_paths)}) "
                f"and {val_subdir} ({len(val_paths)})"
            )
    else:
        episode_paths = _collect_npz_episodes(cfg.record_dir)   # Collect all `.npz` files in record_dir
        
        # prevent val dataset empty
        if cfg.val_episodes < 1:
            raise ValueError("val_episodes must be >= 1")

        if len(episode_paths) <= cfg.val_episodes:
            raise ValueError(
                f"Need more than {cfg.val_episodes} episodes; found {len(episode_paths)} in {cfg.record_dir}"
            )

        # Deterministic ordered split (no random episode shuffling)
        train_paths = episode_paths[: -cfg.val_episodes]    # All but the last N episodes for training
        val_paths = episode_paths[-cfg.val_episodes :]      # Last N episodes for validation

    print(f"Training episodes ({len(train_paths)}): {[p.name for p in train_paths]}")
    print(f"Validation episodes ({len(val_paths)}): {[p.name for p in val_paths]}")

    train_ds = EpisodeWindowDataset(
        train_paths, 
        seq_len=cfg.seq_len, 
        stride=cfg.stride,
        in_features=cfg.in_features,
        out_features=cfg.out_features,
    )
    
    val_ds = EpisodeWindowDataset(
        val_paths, 
        seq_len=cfg.seq_len, 
        stride=cfg.stride,
        in_features=cfg.in_features,
        out_features=cfg.out_features,
    )

    first_item = train_ds[0]  # Fetch first sample to validate feature dimensionality
    sample_x = first_item[0]  # Extract input tensor `[T, F]`
    
    # Guard against input feature width mismatch
    if sample_x.shape[-1] != cfg.in_features:
        raise ValueError(
            f"Feature mismatch: dataset has {sample_x.shape[-1]} features, "
            f"but TrainConfig.in_features is {cfg.in_features}"
        )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = ObstacleCfCModel(cfg).to(device)
    
    # Verify model input/output dimensions before training
    model.eval()

    with torch.no_grad():
        dummy_input = torch.zeros(
            2, cfg.seq_len, cfg.in_features, device=device
        )
        dummy_output, _ = model(dummy_input)

    expected_shape = (2, cfg.seq_len, cfg.out_features)

    if dummy_output.shape != expected_shape:
        raise ValueError(
            f"Model output shape mismatch: expected {expected_shape}, "
            f"got {tuple(dummy_output.shape)}"
        )
    
    if not torch.isfinite(dummy_output).all():
        raise ValueError(
            "Model produced NaN or Inf values during shape test."
        )
    
    # Switches the model back to training mode.
    model.train()
    
    # Creates an unreduced SmoothL1 loss function.
    # Per-element losses are required so different command dimensions can be weighted.
    criterion = nn.SmoothL1Loss(beta=cfg.smooth_l1_beta, reduction="none")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.out_dir) / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, default=str)
    
    best_val_loss = float("inf")
    best_ckpt = run_dir / "cfc_autoncp_best.pt"
    history: list[dict[str, float]] = []

    print(
        f"Device: {device} | "
        f"Train eps: {len(train_paths)} ({len(train_ds)} win) | "
        f"Val eps: {len(val_paths)} ({len(val_ds)} win)"
    )

    for epoch in range(1, cfg.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        tr = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            grad_clip=cfg.grad_clip,
            cmd_weights=cfg.cmd_weights,
            smoothness_weight=cfg.smoothness_weight,
        )
        va = run_epoch(
            model, 
            val_loader, 
            criterion, 
            device, 
            optimizer=None,
            cmd_weights=cfg.cmd_weights,
            smoothness_weight=0.0,
            )

        scheduler.step()
        
        row = {
            "epoch": float(epoch),
            "lr": float(current_lr),
            "train_loss": tr["loss"],
            "val_loss": va["loss"],
            "val_v_mae": va["v_mae"],
            "val_w_mae": va["w_mae"],
        }
        history.append(row)

        if va["loss"] < best_val_loss:
            best_val_loss = va["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": best_val_loss,
                    "config": asdict(cfg),
                },
                best_ckpt,
            )

        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"train_loss={tr['loss']:.4f} | val_loss={va['loss']:.4f} | "
            f"val_v_mae={va['v_mae']:.4f} | val_w_mae={va['w_mae']:.4f}"
        )

    save_loss_curve(history, run_dir / "loss_curve.png")
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Done. Best val_loss={best_val_loss:.4f}, saved to {best_ckpt}")

if __name__ == "__main__":
    main()