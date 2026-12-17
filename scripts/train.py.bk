import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from dataclasses import dataclass
from torch.utils.data import DataLoader
from ncps.torch import CfC
from ncps.wirings import AutoNCP
from torch.utils.data import DataLoader

from scripts.dataset import EpisodeWindowDataset
from scripts.model import ObstacleCfCModel

# gent the script directory
SCRIPTS_DIR = Path(__file__).resolve().parent

# ensures Python can find local project modules
# e.g.: SCRIPTS_DIR = /home/user/turlebot3_ws/src/robot_lnn/scripts
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
    
@dataclass
class TrainConfig:
    seed: int = 42                      # fixes random numbers so training is repeatable
    seq_len: int = 20                   # one training sample contains 20 time steps
    stride: int = 1                     # move the window forward by one step
    batch_size: int = 64                # train on 64 windows at once
    epochs: int = 25                    # train through the complete dataset 25 times
    lr: float = 1e-3                    # learning rate
    weight_decay: float = 1e-4          # helps prevent overfitting, 帮助防止过度拟合。
    grad_clip: float = 1.0              # limits gradient size, 限制梯度大小，防止训练突然变得不稳定。
    smooth_l1_beta: float = 0.1
    val_episodes: int = 3
    in_features: int = 32               # the model receives 32 input values.
    out_features: int = 2               # the model returns 2 outputs: Linear velocity cmd_v, Angular velocity cmd_w
    cfc_units: int = 32
    cfc_output_units: int = 4
    cfc_sparsity: float = 0.5
    record_dir: Path = SCRIPTS_DIR.parent / "record_data" / "odom_scan_head_goal"
    out_dir: Path = SCRIPTS_DIR.parent / "runs"

def save_loss_curve(history: list[dict[str, float]], out_path: Path) -> None:
    epochs = np.arange(1, len(history) + 1)
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]

    # compares training loss and validation loss
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(epochs, tr_loss, label="Train Loss")
    axes[0].plot(epochs, va_loss, label="Val Loss")
    axes[0].set_ylabel("SmoothL1 Loss")
    axes[0].set_title("CfC + AutoNCP Training & Validation")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # MAE means mean absolute error
    # it shows how far the predicted velocities are from the target velocities
    axes[1].plot(epochs, [h["val_v_mae"] for h in history], label="Val cmd_v MAE (m/s)")
    axes[1].plot(epochs, [h["val_w_mae"] for h in history], label="Val cmd_w MAE (rad/s)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    
# compares predicted values with correct values
def compute_cmd_mae(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """Return mean absolute error for cmd_v (col 0) and cmd_w (col 1)."""
    # pred - target: calculates prediction error
    # torch.abs: removes negative signs
    # mean(dim=(0, 1)): averages over batch and time dimensions.
    err = torch.abs(pred - target).mean(dim=(0, 1))
    
    # Returns separate MAE values:

    # err[0]: linear velocity error
    # err[1]: angular velocity error

    return float(err[0].item()), float(err[1].item())

def run_epoch(
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
        optimizer: torch.optim.Optimizer | None = None,
        grad_clip: float = 1.0,
    ) -> dict[str, float]:
    
    # if an optimizer is provided, this is training, else validation
    is_train = optimizer is not None
    
    # is_train:
    # True: enables training behavior.
    # False: enables evaluation behavior.
    model.train(is_train)

    total_loss = 0.0
    total_v_mae = 0.0
    total_w_mae = 0.0
    total_samples = 0

    # Processes one batch at a time
    for batch in loader:
        # Moves input and target tensors to CPU or GPU.
        # Typical shapes:
        # x_win: [batch_size, seq_len, in_features]
        #        [64, 20, 21]

        # y_win: [batch_size, seq_len, out_features]
        #        [64, 20, 2]
        x_win, y_win = batch[0].to(device), batch[1].to(device)
        
        # Gets the number of samples in this batch
        batch_size = x_win.shape[0]

        if is_train:
            # Clears gradients from the previous batch
            optimizer.zero_grad()

        # if in validation step: is_train = False
        # Enables gradient calculation during training
        # Disables it during validation
        with torch.set_grad_enabled(is_train):
            # Sends input data through the model
            # _ ignores the second returned value, usually model state
            pred_win, _ = model(x_win)
            # Compares prediction with the correct target
            loss = criterion(pred_win, y_win)

            if is_train:
                # Calculates gradients during backpropagation
                loss.backward()
                # Prevents gradients from becoming extremely large
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                # Updates model weights using AdamW
                optimizer.step()

        """
        MAE is an evaluation metric
        MAE is not used for gradient calculation.
        It tells you the average robot-control error in understandable units.
        
        e.g: 
        cmd_v MAE = 0.08 m/s
        cmd_w MAE = 0.04 rad/s
        This means the model's linear velocity prediction is wrong by approximately 0.08 m/s on average.
        This means angular velocity is wrong by approximately 0.04 rad/s on average.
        detach() is important because MAE is only for measurement:
        It removes the prediction tensor from the gradient system.
        It avoids wasting memory.
        """
        v_mae, w_mae = compute_cmd_mae(pred_win.detach(), y_win)
        # Adds the batch loss multiplied by its sample count
        total_loss += float(loss.item()) * batch_size
        # Accumulates linear and angular velocity MAE
        total_v_mae += v_mae * batch_size
        total_w_mae += w_mae * batch_size
        total_samples += batch_size

    # Prevents division by zero
    denom = max(1, total_samples)
    
    # Returns the average loss and MAE for the whole dataset
    return {
        "loss": total_loss / denom,
        "v_mae": total_v_mae / denom,
        "w_mae": total_w_mae / denom,
    }
    
def main() -> None:
    cfg = TrainConfig()
    
    # Makes NumPy and PyTorch random behavior repeatable
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    episode_paths = sorted(cfg.record_dir.glob("ep_*.npz"))
    
    if len(episode_paths) <= cfg.val_episodes:
        raise ValueError(
            f"Need more than {cfg.val_episodes} episodes; found {len(episode_paths)}"
        )
    
    # random shuffle dataset
    # rng = np.random.default_rng(cfg.seed)
    # shuffled_paths = [
    #     episode_paths[i] for i in rng.permutation(len(episode_paths))
    # ]
    
    # Uses the first episodes for training.
    train_paths = episode_paths[:-cfg.val_episodes]
    # Uses later episodes for validation.
    val_paths = episode_paths[-cfg.val_episodes:]

    print(f"Training episodes: {[p.name for p in train_paths]}")
    print(f"Validation episodes: {[p.name for p in val_paths]}")

    train_ds = EpisodeWindowDataset(train_paths, seq_len=cfg.seq_len, stride=cfg.stride)
    val_ds = EpisodeWindowDataset(val_paths, seq_len=cfg.seq_len, stride=cfg.stride)

    # for i, (X_ep, y_ep) in enumerate(train_ds.episodes):
    #     print(f"Episode {i + 1}: X={tuple(X_ep.shape)}, y={tuple(y_ep.shape)}")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = ObstacleCfCModel(cfg).to(device)
    """
    use SmoothL1 for the training loss
    Tells PyTorch how strongly to update model weights.
    For small errors, it behaves like L2 loss.
    For large errors, it behaves like L1 loss.
    It is usually smoother and more stable during optimization.
    MAE could be used as the loss too, but SmoothL1 is usually less sensitive to random large errors
    
    Because this controls robot motion, start with SmoothL1.
    
    MSELoss	You strongly punish large errors	对大误差惩罚很重
    SmoothL1Loss	Balanced between MSE and L1	平衡平方误差和绝对误差
    L1Loss	Directly optimize average absolute error	直接优化平均绝对误差
    Huber Loss	Robust regression; SmoothL1 is Huber-like	对异常值较稳健
    """
    criterion = nn.SmoothL1Loss(beta=cfg.smooth_l1_beta)
    
    """
    AdamW
    Good default for neural networks.
    Separates weight decay from the main gradient update.
    Works well for moderate datasets.
    
    Before changing optimizers, test different learning rates:
    3e-4
    1e-3
    3e-3

    SGD:
    More sensitive to learning-rate choice.
    Can be very effective but often needs tuning.
    
    Adam:
    Similar to AdamW.
    Uses weight decay differently.

    If training:
        Loss becomes NaN: lower the learning rate.
        Loss decreases too slowly: raise the learning rate cautiously.
        Validation loss rises while training loss falls: overfitting.
    """
    
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_ckpt = cfg.out_dir / "cfc_autoncp_best.pt"
    history: list[dict[str, float]] = []
    
    print(
        f"Device: {device} | Train eps: {len(train_ds)} ({len(train_ds)} win) | "
        f"Val eps: {len(val_ds)} ({len(val_ds)} win)"
    )

    for epoch in range(1, cfg.epochs + 1):
        tr = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            grad_clip=cfg.grad_clip,
        )
        
        va = run_epoch(model, val_loader, criterion, device, optimizer=None)
        
        row = {
            "epoch": float(epoch),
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
    print(f"Done. Best val_loss={best_val_loss:.4f}, saved to {best_ckpt}")

if __name__ == "__main__":
    main()