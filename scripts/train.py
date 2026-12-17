from dataclasses import dataclass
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

@dataclass
class TrainConfig:
    seed: int = 42
    seq_len: int = 20
    stride: int = 1
    batch_size: int = 32
    epochs: int = 25
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    smooth_l1_beta: float = 0.1
    smoothness_weight: float = 0.01  # set > 0 (e.g., 0.02) to penalize jerky step changes
    cmd_weights: tuple[float, float] = (1.0, 1.2)  # (cmd_v, cmd_w) 權重
    val_episodes: int = 1
    in_features: int = 32
    out_features: int = 2
    cfc_units: int = 32
    cfc_output_units: int = 4
    cfc_sparsity: float = 0.5
    record_dir: Path = SCRIPTS_DIR.parent / "record_data" / "lnn_data_smooth"
    out_dir: Path = SCRIPTS_DIR.parent / "runs"


def save_loss_curve(history: list[dict[str, float]], out_path: Path) -> None:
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
    err = torch.abs(pred - target).mean(dim=(0, 1))
    return float(err[0].item()), float(err[1].item())


def compute_loss(
    pred_win: torch.Tensor,
    y_win: torch.Tensor,
    criterion: nn.Module,
    cmd_weights: tuple[float, float] = (1.0, 1.0),
    smoothness_weight: float = 0.0,
) -> torch.Tensor:
    # loss = criterion(pred_win, y_win)
    # if smoothness_weight > 0.0 and pred_win.shape[1] > 1:
    #     diff = pred_win[:, 1:, :] - pred_win[:, :-1, :]
    #     loss = loss + smoothness_weight * torch.mean(diff * diff)
    # return loss

    per_elem = criterion(pred_win, y_win)  # [B, T, 2]
    w_tensor = torch.tensor(cmd_weights, device=pred_win.device, dtype=pred_win.dtype)
    loss = (per_elem * w_tensor).mean()

    if smoothness_weight > 0.0 and pred_win.shape[1] > 1:
        diff = pred_win[:, 1:, :] - pred_win[:, :-1, :]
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
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_v_mae = 0.0
    total_w_mae = 0.0
    total_samples = 0

    for batch in loader:
        x_win, y_win = batch[0].to(device), batch[1].to(device)
        batch_size = x_win.shape[0]

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            pred_win, _ = model(x_win)
            loss = compute_loss(
                pred_win,
                y_win,
                criterion,
                cmd_weights=cmd_weights,
                smoothness_weight=smoothness_weight if is_train else 0.0,
            )

            if is_train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

        v_mae, w_mae = compute_cmd_mae(pred_win.detach(), y_win)
        total_loss += float(loss.item()) * batch_size
        total_v_mae += v_mae * batch_size
        total_w_mae += w_mae * batch_size
        total_samples += batch_size

    denom = max(1, total_samples)
    return {
        "loss": total_loss / denom,
        "v_mae": total_v_mae / denom,
        "w_mae": total_w_mae / denom,
    }

def parse_args() -> argparse.Namespace:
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
    if not directory.exists() or not directory.is_dir():
        return []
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

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_subdir = cfg.record_dir / "train" / "straight"
    val_subdir = cfg.record_dir / "val" / "straight"
    
    if train_subdir.is_dir() and val_subdir.is_dir():
        train_paths = _collect_npz_episodes(train_subdir)
        val_paths = _collect_npz_episodes(val_subdir)
        if not train_paths or not val_paths:
            raise ValueError(
                f"Expected non-empty .npz episodes in both {train_subdir} ({len(train_paths)}) "
                f"and {val_subdir} ({len(val_paths)})"
            )
    else:
        episode_paths = _collect_npz_episodes(cfg.record_dir)
        if len(episode_paths) <= cfg.val_episodes:
            raise ValueError(
                f"Need more than {cfg.val_episodes} episodes; found {len(episode_paths)} in {cfg.record_dir}"
            )
            
    # episode_paths = sorted(cfg.record_dir.glob("ep_*.npz"))
    # if len(episode_paths) <= cfg.val_episodes:
    #     raise ValueError(
    #         f"Need more than {cfg.val_episodes} episodes; found {len(episode_paths)} in {cfg.record_dir}"
    #     )

        # Deterministic ordered split (no random episode shuffling)
        train_paths = episode_paths[: -cfg.val_episodes]
        val_paths = episode_paths[-cfg.val_episodes :]

    print(f"Training episodes ({len(train_paths)}): {[p.name for p in train_paths]}")
    print(f"Validation episodes ({len(val_paths)}): {[p.name for p in val_paths]}")

    train_ds = EpisodeWindowDataset(train_paths, seq_len=cfg.seq_len, stride=cfg.stride)
    val_ds = EpisodeWindowDataset(val_paths, seq_len=cfg.seq_len, stride=cfg.stride)

    first_item = train_ds[0]
    sample_x = first_item[0]
    
    if sample_x.shape[-1] != cfg.in_features:
        raise ValueError(
            f"Feature mismatch: dataset has {sample_x.shape[-1]} features, "
            f"but TrainConfig.in_features is {cfg.in_features}"
        )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = ObstacleCfCModel(cfg).to(device)
    criterion = nn.SmoothL1Loss(beta=cfg.smooth_l1_beta, reduction="none")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr
    )
    
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_ckpt = cfg.out_dir / "cfc_autoncp_best.pt"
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
                    "config": cfg,
                },
                best_ckpt,
            )

        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"train_loss={tr['loss']:.4f} | val_loss={va['loss']:.4f} | "
            f"val_v_mae={va['v_mae']:.4f} | val_w_mae={va['w_mae']:.4f}"
        )

    save_loss_curve(history, cfg.out_dir / "loss_curve.png")
    with (cfg.out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Done. Best val_loss={best_val_loss:.4f}, saved to {best_ckpt}")



if __name__ == "__main__":
    main()