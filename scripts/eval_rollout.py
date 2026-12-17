"""
The script measures how closely the model predicts the human teleoperation commands
cmd_v: linear velocity in m/s
cmd_w: angular velocity in rad/s

X columns 0–2:   dt and odometry velocities
X columns 3–20:  18 LiDAR sectors
X column 21:     normalized goal distance
X column 22:     normalized goal heading
y columns 0–1:   target linear and angular commands

"""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch
import argparse

from model import ObstacleCfCModel

SCRIPTS_DIR = Path(__file__).resolve().parent
# PKG_DIR = SCRIPTS_DIR.parent
# TEST_DATA_DIR = Path("/home/user/turlebot3_ws/src/robot_lnn/record_data/odom_scan_head_goal/test")

    # ckpt_path = PKG_DIR / "runs" / "cfc_goal_best.pt"
    # out_dir = PKG_DIR / "runs"
    
DEFAULT_TEST_DIR = SCRIPTS_DIR.parent / "record_data" / "lnn_data_smooth" / "test"
DEFAULT_OUT_DIR = SCRIPTS_DIR.parent / "runs" / "eval_compare"

# train.py serializes TrainConfig while running as the "__main__" module.
# Register the equivalent class name here so older checkpoints can be loaded.
from train import TrainConfig
setattr(sys.modules["__main__"], "TrainConfig", TrainConfig)

def load_model(ckpt_path: Path, device: torch.device) -> tuple[ObstacleCfCModel, object]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = ObstacleCfCModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg

def list_test_episode_files(test_dir: Path, pattern: str = "ep_*.npz") -> list[Path]:
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory does not exist: {test_dir}")
    files = sorted(test_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No '{pattern}' files found in {test_dir}")
    return files

def split_episode_files(
    episode_paths: list[Path], val_episodes: int = 3
) -> tuple[list[Path], list[Path]]:
    """Split episode paths into train and validation sets by episode."""
    if len(episode_paths) <= val_episodes or val_episodes < 1:
        raise ValueError(
            f"Need > {val_episodes} episodes and val_episodes >= 1, got {len(episode_paths)}"
        )
    return episode_paths[:-val_episodes], episode_paths[-val_episodes:]

@torch.no_grad()
def rollout_episode(
    model: ObstacleCfCModel, x_arr: np.ndarray, device: torch.device
) -> np.ndarray:
    """Run causal step-by-step rollout across an entire episode (L, 21) -> (L, 2)."""
    preds: list[np.ndarray] = []
    hx = None           # hx is the CfC model's internal memory.
                        # For the first step: hx = no previous memory
                        # For later steps: hx = memory from the previous timestep

    for t in range(x_arr.shape[0]):
        # Each loop processes exactly one sensor sample
        # For one episode row: x_arr[t] shape: [21]
        # The tensor becomes: [1, 1, 21]
        step_x = torch.from_numpy(x_arr[t : t + 1]).unsqueeze(0).to(device)  # (1, 1, 23)
        # out contains the predicted velocity commands.
        # hx contains the updated network memory.
        out, hx = model(step_x, hx)
        preds.append(out[0, -1].cpu().numpy())

    # The result shape is: [L, 2], where L is the number of episode steps.
    return np.stack(preds, axis=0)

def list_test_episode_files(
    test_dir: Path = DEFAULT_TEST_DIR, pattern: str = "*.npz"
) -> list[Path]:
    """Return sorted test episode paths from test/lnn_data."""
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory does not exist: {test_dir}")
    files = sorted(test_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No '{pattern}' files found in {test_dir}")
    return files

def compute_episode_metrics(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    pred_arr: np.ndarray,
    high_w_thresh: float = 0.3,
    near_lidar_thresh: float = 0.35,
) -> dict[str, float]:
    v_err = np.abs(pred_arr[:, 0] - y_arr[:, 0])
    w_err = np.abs(pred_arr[:, 1] - y_arr[:, 1])

    dv = np.diff(pred_arr[:, 0])
    dw = np.diff(pred_arr[:, 1])

    high_w_mask = np.abs(y_arr[:, 1]) >= high_w_thresh
    min_front_lidar = np.min(x_arr[:, 9:15], axis=1)
    near_mask = min_front_lidar <= near_lidar_thresh

    return {
        "v_mae": float(np.mean(v_err)),
        "w_mae": float(np.mean(w_err)),
        "dv_std": float(np.std(dv)) if len(dv) > 0 else 0.0,
        "dw_std": float(np.std(dw)) if len(dw) > 0 else 0.0,
        "dv_max": float(np.max(np.abs(dv))) if len(dv) > 0 else 0.0,
        "dw_max": float(np.max(np.abs(dw))) if len(dw) > 0 else 0.0,
        "high_w_mae": float(np.mean(w_err[high_w_mask])) if np.any(high_w_mask) else float("nan"),
        "near_obs_v_mae": float(np.mean(v_err[near_mask])) if np.any(near_mask) else float("nan"),
        "near_obs_w_mae": float(np.mean(w_err[near_mask])) if np.any(near_mask) else float("nan"),
    }
    
"""
# The first graph compares:
Human target linear velocity
Model predicted linear velocity

Good result:

Two lines closely overlap.
The model predicts acceleration and stopping behavior.
Prediction does not oscillate excessively.
Possible problem:

A delayed line means the model reacts too late.
A very different line means the model learned the wrong speed pattern.
High-frequency changes may indicate instability.

# Read the second plot
Human target angular velocity
Model predicted angular velocity

Interpretation:

Positive cmd_w: turns in one direction.
Negative cmd_w: turns in the opposite direction.
Near zero: drives mostly straight.
Good result:

The model predicts turns at approximately the correct time.
Turning direction is correct.
Turning magnitude is close.
Angular velocity is often harder to predict because a small timing difference creates a large MAE.

Read the LiDAR graph

The script finds the smallest normalized distance in the front sector
    0.0 = obstacle close or in front
    1.0 = no obstacle close in front

Use this graph to identify whether the model errors happen near obstacles or in open space.
    Obstacle approaches while predicted cmd_v remains high

This suggests the model did not learn obstacle avoidance sufficiently.
    Prediction and target differ while front LiDAR is near 0

The model may have difficulty handling close obstacles.
"""

def plot_rollout(
    ep_path: Path,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    pred_arr: np.ndarray,
    out_path: Path,
) -> None:
    steps = np.arange(x_arr.shape[0])
    # Front-ish LiDAR sectors around middle indices (cols 3..20 -> sectors 0..17)
    min_front_lidar = np.min(x_arr[:, 9:15], axis=1)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(steps, y_arr[:, 0], label="Target cmd_v (m/s)")
    axes[0].plot(steps, pred_arr[:, 0], "--", label="Pred cmd_v (m/s)")
    axes[0].set_ylabel("Linear vel (m/s)")
    axes[0].set_title(f"Validation Rollout Inspection: {ep_path.name}")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, y_arr[:, 1], label="Target cmd_w (rad/s)")
    axes[1].plot(steps, pred_arr[:, 1], "--", label="Pred cmd_w (rad/s)")
    axes[1].set_ylabel("Angular vel (rad/s)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, min_front_lidar, color="tab:green", label="Min front LiDAR (norm)")
    axes[2].set_xlabel("Timestep")
    axes[2].set_ylabel("Norm range")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    
def plot_rollout_multi(
    ep_path: Path,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    preds_by_name: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    steps = np.arange(x_arr.shape[0])
    min_front_lidar = np.min(x_arr[:, 9:15], axis=1)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(steps, y_arr[:, 0], label="Target cmd_v (m/s)", linewidth=1.8)
    for name, pred in preds_by_name.items():
        axes[0].plot(steps, pred[:, 0], "--", label=f"{name} cmd_v", alpha=0.85)
    axes[0].set_ylabel("Linear vel (m/s)")
    axes[0].set_title(f"Test Rollout Comparison: {ep_path.name}")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, y_arr[:, 1], label="Target cmd_w (rad/s)", linewidth=1.8)
    for name, pred in preds_by_name.items():
        axes[1].plot(steps, pred[:, 1], "--", label=f"{name} cmd_w", alpha=0.85)
    axes[1].set_ylabel("Angular vel (rad/s)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, min_front_lidar, color="tab:green", label="Min front LiDAR (norm)")
    axes[2].set_xlabel("Timestep")
    axes[2].set_ylabel("Norm range")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    
# def main() -> None:
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     ckpt_path = PKG_DIR / "runs" / "cfc_autoncp_best.pt"
#     out_path = PKG_DIR / "runs" / "val_rollout.png"

#     all_episodes = list_episode_files(PKG_DIR / "record_data")
#     _, val_episodes = split_episode_files(all_episodes, val_episodes=3)
#     target_ep = val_episodes[1]

#     with np.load(target_ep) as data:
#         x_arr = np.asarray(data["X"], dtype=np.float32)
#         y_arr = np.asarray(data["y"], dtype=np.float32)

#     model, _ = load_model(ckpt_path, device)
#     pred_arr = rollout_episode(model, x_arr, device)
#     plot_rollout(target_ep, x_arr, y_arr, pred_arr, out_path)

#     v_mae = float(np.mean(np.abs(pred_arr[:, 0] - y_arr[:, 0])))
#     w_mae = float(np.mean(np.abs(pred_arr[:, 1] - y_arr[:, 1])))
#     print(f"Episode: {target_ep.name} | cmd_v MAE={v_mae:.4f} m/s | cmd_w MAE={w_mae:.4f} rad/s")
#     print(f"Saved rollout figure to {out_path}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and compare CfC checkpoints on unseen episodes.")
    parser.add_argument(
        "--ckpts",
        nargs="+",
        type=Path,
        required=True,
        help="Paths to checkpoint .pt files (e.g., w01.pt w005.pt w000.pt)",
    )
    parser.add_argument(
        "--names",
        nargs="+",
        type=str,
        default=None,
        help="Optional labels matching --ckpts (e.g., sw=0.01 sw=0.005 sw=0.0)",
    )
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--pattern", type=str, default="ep_*.npz")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    
    if args.names is not None and len(args.names) != len(args.ckpts):
        raise ValueError("--names must have the same length as --ckpts")
    
    ckpt_labels = (
        args.names if args.names is not None else [p.stem for p in args.ckpts]
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # ckpt_path = PKG_DIR / "runs" / "cfc_goal_best.pt"
    # out_dir = PKG_DIR / "runs"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    test_episodes = list_test_episode_files(DEFAULT_TEST_DIR, pattern="*.npz")
    episodes_data: list[tuple[Path, np.ndarray, np.ndarray]] = []
    
    for ep_path in test_episodes:
        with np.load(ep_path) as data:
            x_arr = np.asarray(data["X"], dtype=np.float32)
            y_arr = np.asarray(data["y"], dtype=np.float32)
        if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
            raise ValueError(f"{ep_path.name}: contains NaN or inf")
        episodes_data.append((ep_path, x_arr, y_arr))

    for label, ckpt_path in zip(ckpt_labels, args.ckpts):
        model, cfg = load_model(ckpt_path, device)
        preds_by_ep: dict[str, np.ndarray] = {}
        ep_metrics_list: list[dict[str, float]] = []

        for ep_path, x_arr, y_arr in episodes_data:
            if x_arr.ndim != 2 or x_arr.shape[1] != cfg.in_features:
                raise ValueError(
                    f"{ep_path.name}: expected X (*, {cfg.in_features}), got {x_arr.shape}"
                )
            pred_arr = rollout_episode(model, x_arr, device)
            preds_by_ep[ep_path.name] = pred_arr
            m = compute_episode_metrics(x_arr, y_arr, pred_arr)
            ep_metrics_list.append(m)
            print(
                f"[{label}] {ep_path.name} | "
                f"v_mae={m['v_mae']:.4f} w_mae={m['w_mae']:.4f} | "
                f"dv_std={m['dv_std']:.4f} dw_std={m['dw_std']:.4f} | "
                f"high_w_mae={m['high_w_mae']:.4f}"
            )

        mean_metrics = {
            k: float(np.nanmean([d[k] for d in ep_metrics_list]))
            for k in ep_metrics_list[0]
        }
        print(
            f"==> [{label}] Mean across {len(episodes_data)} eps: "
            f"v_mae={mean_metrics['v_mae']:.4f}, w_mae={mean_metrics['w_mae']:.4f}, "
            f"dv_std={mean_metrics['dv_std']:.4f}, dw_std={mean_metrics['dw_std']:.4f}, "
            f"high_w_mae={mean_metrics['high_w_mae']:.4f}, "
            f"near_v_mae={mean_metrics['near_obs_v_mae']:.4f}\n"
        )

        # 存每個模型的各 episode 預測，方便畫同一張多模型對照圖
        np.savez(args.out_dir / f"preds_{label}.npz", **preds_by_ep)

    # 畫出每筆測試 episode 的多模型對照圖
    all_labels_preds = {
        label: dict(np.load(args.out_dir / f"preds_{label}.npz"))
        for label in ckpt_labels
    }
    for ep_path, x_arr, y_arr in episodes_data:
        per_model_pred = {
            label: all_labels_preds[label][ep_path.name] for label in ckpt_labels
        }
        fig_path = args.out_dir / f"compare_{ep_path.stem}.png"
        plot_rollout_multi(ep_path, x_arr, y_arr, per_model_pred, fig_path)
        print(f"Saved comparison plot: {fig_path}")
        
#     model, cfg = load_model(ckpt_path, device)
#     print(f"Checkpoint expects {cfg.in_features} input features")
    
#     all_v_mae: list[float] = []
#     all_w_mae: list[float] = []

#     for ep_path in test_episodes:
#         with np.load(ep_path) as data:
#             x_arr = np.asarray(data["X"], dtype=np.float32)
#             y_arr = np.asarray(data["y"], dtype=np.float32)

#         if x_arr.ndim != 2 or x_arr.shape[1] != cfg.in_features:
#             raise ValueError(
#                 f"{ep_path.name}: checkpoint expects X (*, {cfg.in_features}), "
#                 f"got {x_arr.shape}"
#             )
#         if y_arr.shape != (len(x_arr), cfg.out_features):
#             raise ValueError(
#                 f"{ep_path.name}: expected y ({len(x_arr)}, {cfg.out_features}), "
#                 f"got {y_arr.shape}"
#             )
#         if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
#             raise ValueError(f"{ep_path.name}: data contains NaN or infinity")
                
#         pred_arr = rollout_episode(model, x_arr, device)
#         v_mae = float(np.mean(np.abs(pred_arr[:, 0] - y_arr[:, 0])))
#         w_mae = float(np.mean(np.abs(pred_arr[:, 1] - y_arr[:, 1])))
#         all_v_mae.append(v_mae)
#         all_w_mae.append(w_mae)

#         fig_path = out_dir / f"test_rollout_{ep_path.stem}.png"
#         plot_rollout(ep_path, x_arr, y_arr, pred_arr, fig_path)
#         print(
#             f"Test {ep_path.name} ({x_arr.shape[0]} steps) | "
#             f"cmd_v MAE={v_mae:.4f} m/s | cmd_w MAE={w_mae:.4f} rad/s | saved {fig_path.name}"
#         )

#     print(
#         f"Overall Test Mean ({len(test_episodes)} eps) | "
#         f"cmd_v MAE={np.mean(all_v_mae):.4f} m/s | cmd_w MAE={np.mean(all_w_mae):.4f} rad/s"
#     )
    
if __name__ == "__main__":
    main()
    
    
"""
python eval_rollout.py  --ckpts ../runs/cfc_autoncp_best_smoothness_weight_01.pt ../runs/cfc_autoncp_best_smoothness_weight_005.pt ../runs/cfc_autoncp_best_smoothness_weight_0.pt   --names sw=0.01 sw=0.005 sw=0.0   --test-dir /home/user/turlebot3_ws/src/robot_lnn/record_data/lnn_data_smooth/test
"""
