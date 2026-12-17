import argparse
from pathlib import Path

import numpy as np

INPUT_FEATURES = 32
OUTPUT_FEATURES = 2
NUM_LIDAR_SECTORS = 18

def find_episodes(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix == ".npz" else []
    if path.is_dir():
        return sorted(path.rglob("ep_*.npz"))
    return []

def inspect_episode(path: Path) -> tuple[list[str], list[str], dict | None]:
    errors = []
    warnings = []

    try:
        with np.load(path, allow_pickle=True) as data:
            missing = {"X", "y"} - set(data.files)
            if missing:
                return [f"missing arrays: {', '.join(sorted(missing))}"], warnings, None
            
            X = data["X"]
            y = data["y"]
            
    except Exception as exc:
        # invalid_episodes.append((path.name, [f"load error: {exc}"]))
        # continue
        return [f"could not read file: {exc}"], warnings, None

    # X: (number_of_steps, 23)
    if X.ndim != 2 or X.shape[1] != INPUT_FEATURES or X.shape[0] < 2:
        errors.append(f"expected X shape (steps, {INPUT_FEATURES}), got {X.shape}")
        
    # y: [linear_velocity, angular_velocity]
    if y.ndim != 2 or y.shape[1] != OUTPUT_FEATURES or y.shape[0] != X.shape[0]:
        errors.append(f"expected y shape (steps, {OUTPUT_FEATURES}), got {y.shape}")
        
    if X.ndim == 2 and y.ndim == 2 and X.shape[0] != y.shape[0]:
        errors.append(f"step count differs: X has {len(X)}, y has {len(y)}")
    if X.ndim == 2 and X.shape[0] == 0:
        errors.append("episode has no samples")
    
    if not np.issubdtype(X.dtype, np.number):
        errors.append(f"X must be numeric, got {X.dtype}")
    if not np.issubdtype(y.dtype, np.number):
        errors.append(f"y must be numeric, got {y.dtype}")
    if errors:
        return errors, warnings, None
        
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    
    if not np.isfinite(X).all():
        errors.append("X contains NaN or infinite values")
    if not np.isfinite(y).all():
        errors.append("y contains NaN or infinite values")
    if errors:
        return errors, warnings, None
    
    # check time
    dt = X[:, 0]
    if np.any(dt <= 0) or np.any(dt > 0.5):
        errors.append(f"dt must be in (0, 0.5], got [{dt.min():.4f}, {dt.max():.4f}]")
    
    # check lidar data
    lidar_start = 3
    lidar_end = lidar_start + NUM_LIDAR_SECTORS
    lidar = X[:, lidar_start:lidar_end]
    if np.any((lidar < 0.0) | (lidar > 1.0)):
        errors.append("normalized LiDAR sectors (X[:, 3:21]) are outside [0, 1]")

    # check distance and heading
    goal_distance = X[:, 21]
    goal_heading = X[:, 22]
    if np.any((goal_distance < 0.0) | (goal_distance > 1.0)):
        errors.append("normalized goal distance (X[:, 21]) is outside [0, 1]")
    if np.any((goal_heading < -1.0) | (goal_heading > 1.0)):
        errors.append("normalized goal heading (X[:, 22]) is outside [-1, 1]")

    if np.allclose(y, 0.0, atol=1e-6):
        warnings.append("all command targets are zero")
    if np.ptp(goal_distance) <= 1e-6:
        warnings.append("goal distance is constant throughout the episode")
    if np.ptp(goal_heading) <= 1e-6:
        warnings.append("goal heading is constant throughout the episode")

    stats = {
        "steps": len(X),
        "dt": (dt.min(), dt.max()),
        "v": (y[:, 0].min(), y[:, 0].max()),
        "w": (y[:, 1].min(), y[:, 1].max()),
        "goal_distance": (goal_distance.min(), goal_distance.max()),
        "goal_heading": (goal_heading.min(), goal_heading.max()),
    }

    return errors, warnings, stats
    
def main() -> int:
    parser = argparse.ArgumentParser(
            description="Validate robot_lnn training episode arrays and feature ranges."
    )
    
    default_dir = Path(__file__).resolve().parents[1] / "record_data" / "lnn_data_smooth" / "clean_data"
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=default_dir,
        help=f"episode .npz file or directory (default: {default_dir})",
    )
    args = parser.parse_args()
    
    episodes = find_episodes(args.path)

    if not episodes:
        parser.error(f"no .npz episodes found at {args.path}")

    valid_count = 0
    for path in episodes:
        errors, warnings, stats = inspect_episode(path)

        if errors:
            print(f"[INVALID] {path}: {'; '.join(errors)}")
            continue

        valid_count += 1
        print(
            f"[OK] {path.name}: steps={stats['steps']}, "
            f"X=(steps, {INPUT_FEATURES}), y=(steps, {OUTPUT_FEATURES}), "
            f"dt=[{stats['dt'][0]:.3f}, {stats['dt'][1]:.3f}], "
            f"cmd_v=[{stats['v'][0]:.3f}, {stats['v'][1]:.3f}], "
            f"cmd_w=[{stats['w'][0]:.3f}, {stats['w'][1]:.3f}], "
            f"goal_dist=[{stats['goal_distance'][0]:.3f}, {stats['goal_distance'][1]:.3f}], "
            f"goal_heading=[{stats['goal_heading'][0]:.3f}, {stats['goal_heading'][1]:.3f}]"
        )
        for warning in warnings:
            print(f"  [WARN] {warning}")

    invalid_count = len(episodes) - valid_count
    print(f"\nSummary: {valid_count}/{len(episodes)} valid, {invalid_count} invalid")
    return 1 if invalid_count else 0

if __name__ == "__main__":
    raise SystemExit(main())
