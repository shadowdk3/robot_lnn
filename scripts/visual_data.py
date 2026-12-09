import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


NUM_LIDAR_SECTORS = 18
INPUT_FEATURES = 3 + NUM_LIDAR_SECTORS + 2
OUTPUT_FEATURES = 2


def resolve_episode(path: Path) -> Path:
    if path.is_dir():
        episodes = sorted(path.rglob("ep_*.npz"))
        if not episodes:
            raise FileNotFoundError(f"No ep_*.npz files found in {path}")
        return episodes[0]
    if not path.is_file():
        raise FileNotFoundError(f"Episode does not exist: {path}")
    return path


def main() -> None:
    default_path = (
        Path(__file__).resolve().parents[1]
        / "record_data"
        / "odom_scan_head_goal"
        / "ep_015.npz"
    )
    parser = argparse.ArgumentParser(
        description="Plot and explain one goal-aware robot_lnn episode."
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=default_path,
        help="episode .npz file or directory (default: %(default)s)",
    )
    args = parser.parse_args()

    ep_path = resolve_episode(args.path)
    with np.load(ep_path, allow_pickle=False) as data:
        missing = {"X", "y"} - set(data.files)
        if missing:
            raise ValueError(f"{ep_path} is missing arrays: {', '.join(sorted(missing))}")
        X = np.asarray(data["X"])
        y = np.asarray(data["y"])

    if X.ndim != 2 or X.shape[1] != INPUT_FEATURES:
        raise ValueError(
            f"Expected X shape (steps, {INPUT_FEATURES}), got {X.shape}. "
            "This visualizer expects goal-aware episodes with 23 input features."
        )
    if y.ndim != 2 or y.shape[1] != OUTPUT_FEATURES or len(y) != len(X):
        raise ValueError(
            f"Expected y shape ({len(X)}, {OUTPUT_FEATURES}) to match X, got {y.shape}"
        )
    if len(X) == 0:
        raise ValueError("Episode contains no samples")
    if not np.issubdtype(X.dtype, np.number) or not np.issubdtype(y.dtype, np.number):
        raise ValueError(f"X and y must be numeric; got X={X.dtype}, y={y.dtype}")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Episode contains NaN or infinite values")

    steps = len(X)
    t = np.cumsum(X[:, 0]) - X[0, 0] if steps else np.array([])
    lidar_start = 3
    lidar_end = lidar_start + NUM_LIDAR_SECTORS
    lidar = X[:, lidar_start:lidar_end]

    print(f"Episode: {ep_path}")
    print(f"X: shape={X.shape}, dtype={X.dtype}")
    print(f"y: shape={y.shape}, dtype={y.dtype}")
    print(
        "X columns: 0=dt, 1=odom_v, 2=odom_w, "
        "3:21=18 lidar sectors, 21=goal distance, 22=goal heading"
    )
    print("y columns: 0=cmd_v, 1=cmd_w")
    if steps:
        print("\nFirst sample (row 0):")
        print(f"  dt: {X[0, 0]:.4f} s")
        print(f"  odometry velocity: v={X[0, 1]:.4f} m/s, w={X[0, 2]:.4f} rad/s")
        print(f"  normalized lidar sectors X[0, 3:21]: {np.array2string(X[0, 3:21], precision=3)}")
        print(f"  normalized goal distance: {X[0, 21]:.4f}")
        print(f"  normalized goal heading: {X[0, 22]:.4f}")
        print(f"  target command y[0]: v={y[0, 0]:.4f} m/s, w={y[0, 1]:.4f} rad/s")

    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    axes = axes.ravel()
    fig.suptitle(f"Goal-aware episode: {ep_path.name}")

    image = axes[0].imshow(
        lidar.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=(0.0, float(np.sum(X[:, 0])), -0.5, NUM_LIDAR_SECTORS - 0.5),
        vmin=-1.0,
        vmax=1.0,
        cmap="viridis",
    )
    axes[0].set_ylabel("LiDAR sector")
    axes[0].set_title("Normalized LiDAR distances (0 = near, 1 = max range)")
    fig.colorbar(image, ax=axes[0], label="Normalized distance")

    axes[1].plot(t, X[:, 21], label="goal distance (normalized)")
    axes[1].plot(t, X[:, 22], label="goal heading (normalized)")
    axes[1].set_ylabel("Goal features")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, y[:, 0], label="target cmd_v")
    axes[2].plot(t, X[:, 1], label="measured odom_v", alpha=0.8)
    axes[2].set_ylabel("Linear (m/s)")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(t, y[:, 1], label="target cmd_w")
    axes[3].plot(t, X[:, 2], label="measured odom_w", alpha=0.8)
    axes[3].set_ylabel("Angular (rad/s)")
    axes[3].legend(loc="upper right")
    axes[3].grid(True, alpha=0.3)

    axes[4].plot(t, X[:, 0], label="dt")
    axes[4].set_xlabel("Elapsed time (s, accumulated from recorded dt)")
    axes[4].set_ylabel("dt (s)")
    axes[4].legend(loc="upper right")
    axes[4].grid(True, alpha=0.3)
    axes[5].axis("off")

    fig.tight_layout()
    output_path = ep_path.with_name(f"inspect_{ep_path.stem}.png")
    fig.savefig(output_path, dpi=150)
    print(f"\nPlot saved to: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
