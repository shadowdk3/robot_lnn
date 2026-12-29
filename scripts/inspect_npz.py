"""
Validate LNN training dataset episodes stored in NPZ files.

Checks data integrity, input/output dimensions, numerical validity,
LiDAR feature ranges, goal distance and heading ranges, and optional
metadata fields. Reports validation errors, data quality warnings,
episode statistics, and the number of available training sequences.

Supports inspecting individual NPZ files or grouped training,
validation, and testing datasets.
"""

import argparse
from pathlib import Path

import numpy as np

# Expected dimensions of the model input and output.
INPUT_FEATURES = 32
OUTPUT_FEATURES = 2

# Number of LiDAR sectors included in the input feature vector.
NUM_LIDAR_SECTORS = 18

# Optional metadata fields used for inspection only.
# These fields are not passed to the model during training.
OPTIONAL_METADATA = (
    "pose_x",
    "pose_y",
    "pose_yaw",
    "timestamp",
)

# Accepts a file or directory and returns the NPZ episode files that should be inspected.
def find_episodes(path: Path) -> list[Path]:
    # Checks whether the supplied path points directly to a file.
    if path.is_file():
        return [path] if path.suffix == ".npz" else []
    
    # Checks whether the supplied path points to a directory.
    if path.is_dir():
        return sorted(path.rglob("ep_*.npz"))
    
    # Returns an empty list when the supplied path does not exist or is not a valid file or directory.
    return []

def inspect_episode(
    path: Path,         # Identifies the NPZ episode file being inspected.
    seq_len: int = 20,  # Each training sample uses 20 consecutive time steps.
    stride: int = 1,    # Moves forward by 1 time step at a time. 
) -> tuple[list[str], list[str], dict | None]:
    
    """
    Inspect one NPZ episode for data integrity and feature validity.

    Returns:
        errors: List of critical data validation errors.
        warnings: List of non-critical data quality warnings.
        stats: Dictionary containing episode statistics, or None if invalid.
    """
    
    errors = []
    warnings = []

    try:
        with np.load(path, allow_pickle=True) as data:
            missing = {"X", "y"} - set(data.files)
            if missing:
                return [
                    f"missing arrays: {', '.join(sorted(missing))}"
                ], warnings, None
            
            # Load only the model input and target arrays.
            # Additional metadata is excluded from the training input.
            X = data["X"]
            y = data["y"]
            
            metadata = {
                name: data[name]
                for name in OPTIONAL_METADATA
                if name in data.files
            }
            
    except Exception as exc:
        # invalid_episodes.append((path.name, [f"load error: {exc}"]))
        # continue
        return [f"could not read file: {exc}"], warnings, None

    # X: (number_of_steps, 32)
    if X.ndim != 2 or X.shape[1] != INPUT_FEATURES:
        errors.append(
            f"expected X shape (steps, {INPUT_FEATURES}), got {X.shape}"
        )
        
    # y: [linear_velocity, angular_velocity]
    if y.ndim != 2 or y.shape[1] != OUTPUT_FEATURES:
        errors.append(
            f"expected y shape (steps, {OUTPUT_FEATURES}), got {y.shape}"
        )
        
    # Compares sample counts only when both arrays have valid matrix dimensions.
    if X.ndim == 2 and y.ndim == 2:
        # Ensures every input sample has a corresponding target command.
        if X.shape[0] != y.shape[0]:
            errors.append(
                f"step count differs: X has {len(X)}, y has {len(y)}"
            )
    
    # Checks whether the input contains enough samples to represent a time sequence.
    if X.ndim == 2 and X.shape[0] < 2:
        errors.append("episode has too few samples")
    
    # Checks whether the input array contains numerical values.
    if not np.issubdtype(X.dtype, np.number):
        errors.append(f"X must be numeric, got {X.dtype}")
        
    # Checks whether the target array contains numerical values.
    if not np.issubdtype(y.dtype, np.number):
        errors.append(f"y must be numeric, got {y.dtype}")
        
    # Checks whether any structural or data-type problems were found.
    if errors:
        return errors, warnings, None
        
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    
    # Checks every input feature for NaN or positive/negative infinity.
    if not np.isfinite(X).all():
        errors.append("X contains NaN or infinite values")
        
    # Checks every target command for NaN or positive/negative infinity.
    if not np.isfinite(y).all():
        errors.append("y contains NaN or infinite values")
        
    # Checks whether invalid numerical values were found.
    if errors:
        return errors, warnings, None
    
    # Stores the number of time steps in the episode for metadata and sequence validation.
    N = len(X)
    
    # Check optional metadata.
    for name, values in metadata.items():

        if values.shape != (N,):
            errors.append(
                f"{name} expected shape ({N},), got {values.shape}"
            )
            continue

        if not np.issubdtype(values.dtype, np.number):
            errors.append(f"{name} must be numeric")
            continue

        if not np.isfinite(values).all():
            errors.append(f"{name} contains NaN or infinite values")

    # Check timestamp ordering.
    if "timestamp" in metadata:
        timestamp = metadata["timestamp"]

        if np.any(np.diff(timestamp) <= 0):
            errors.append("timestamp must be strictly increasing")
            
    if errors:
        return errors, warnings, None

    # check time
    dt = X[:, 0]
    
    if np.any(dt <= 0) or np.any(dt > 0.5):
        errors.append(
            f"dt must be in (0, 0.5], got [{dt.min():.4f}, {dt.max():.4f}]"
        )
    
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

    if errors:
        return errors, warnings, None
    
    # Warnings
    if np.allclose(y, 0.0, atol=1e-6):
        warnings.append("all command targets are zero")
    
    if np.ptp(goal_distance) <= 1e-6:
        warnings.append("goal distance is constant throughout the episode")
    
    if np.ptp(goal_heading) <= 1e-6:
        warnings.append("goal heading is constant throughout the episode")

    if N < seq_len:
        warnings.append(
            f"not enough samples for seq_len={seq_len}"
        )
        num_sequences = 0
    else:
        num_sequences = (N - seq_len) // stride + 1
        
    stats = {
        "steps": N,
        "sequences": num_sequences,
        "metadata": list(metadata.keys()),
        "dt": (dt.min(), dt.max()),
        "v": (y[:, 0].min(), y[:, 0].max()),
        "w": (y[:, 1].min(), y[:, 1].max()),
        "goal_distance": (
            goal_distance.min(), 
            goal_distance.max()
        ),
        "goal_heading": (
            goal_heading.min(), 
            goal_heading.max()
        ),
    }

    return errors, warnings, stats

def inspect_group(
    label: str,
    episodes: list[Path],
    seq_len: int,
    stride: int,
) -> tuple[int, int, int]:

    print(f"\n{'=' * 60}")
    print(f"{label} ({len(episodes)} episodes)")
    print("=" * 60)

    valid_count = 0
    invalid_count = 0
    total_sequences = 0

    for path in episodes:

        errors, warnings, stats = inspect_episode(
            path,
            seq_len=seq_len,
            stride=stride,
        )

        if errors:
            invalid_count += 1
            print(f"[INVALID] {path.name}")

            for error in errors:
                print(f"  ERROR: {error}")

            continue

        valid_count += 1
        total_sequences += stats["sequences"]

        print(
            f"[OK] {path.name}: "
            f"samples={stats['steps']}, "
            f"sequences={stats['sequences']}, "
            f"v=[{stats['v'][0]:.3f}, {stats['v'][1]:.3f}], "
            f"w=[{stats['w'][0]:.3f}, {stats['w'][1]:.3f}], "
            f"heading=[{stats['goal_heading'][0]:.3f}, "
            f"{stats['goal_heading'][1]:.3f}]"
        )

        if stats["metadata"]:
            print(
                "  Metadata checked: "
                + ", ".join(stats["metadata"])
            )

        for warning in warnings:
            print(f"  WARN: {warning}")

    print(
        f"\n{label} summary: "
        f"{valid_count}/{len(episodes)} valid, "
        f"{invalid_count} invalid, "
        f"{total_sequences} sequences"
    )

    return valid_count, invalid_count, total_sequences

def main() -> int:
    parser = argparse.ArgumentParser(
            description="Validate robot_lnn training episode arrays and feature ranges."
    )
    
    default_dir = (
        Path(__file__).resolve().parents[1] 
        / "record_data" 
    )
    
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=default_dir,
        help=f"episode .npz file or directory (default: {default_dir})",
    )
    
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--stride", type=int, default=1)
    
    args = parser.parse_args()
    
    if args.seq_len <= 0 or args.stride <= 0:
        parser.error("seq-len and stride must be positive")

    root = args.path

    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"
    
    # Explicit train/validation split.
    if train_dir.is_dir() and val_dir.is_dir():

        train_paths = find_episodes(train_dir)
        val_paths = find_episodes(val_dir)
        test_paths = find_episodes(test_dir)

        if not train_paths or not val_paths:
            parser.error(
                "Both train and val directories must contain NPZ files"
            )

        train_result = inspect_group(
            "TRAINING",
            train_paths,
            args.seq_len,
            args.stride,
        )

        val_result = inspect_group(
            "VALIDATION",
            val_paths,
            args.seq_len,
            args.stride,
        )

        test_result = inspect_group(
            "TESTING",
            test_paths,
            args.seq_len,
            args.stride,
        )
        
        # Check that the same file is not in both splits.
        train_set = {p.name for p in train_paths}
        val_set = {p.name for p in val_paths}
        test_set = {p.name for p in test_paths}

        # Compare each pair of dataset splits independently.
        overlaps = {
            "TRAINING / VALIDATION": train_set & val_set,
            "TRAINING / TESTING": train_set & test_set,
            "VALIDATION / TESTING": val_set & test_set,
        }

        has_overlap = False
        
        # Report every overlapping episode to prevent dataset leakage.
        for split_name, overlap in overlaps.items():
            if overlap:
                has_overlap = True
                print(f"\n[ERROR] Episode overlap: {split_name}")
                
                for path in sorted(overlap):
                    print(path)

        if has_overlap:
            return 1

        total_invalid = train_result[1] + val_result[1] + test_result[1]

        print("\n" + "=" * 60)
        print("FINAL DATASET SUMMARY")
        print("=" * 60)
        print(
            f"Training: {train_result[0]} valid episodes, "
            f"{train_result[2]} sequences"
        )
        print(
            f"Validation: {val_result[0]} valid episodes, "
            f"{val_result[2]} sequences"
        )
        print(
            f"Testing: {test_result[0]} valid episodes, "
            f"{test_result[2]} sequences"
        )

        return 1 if total_invalid else 0

    # Single file or ordinary directory.
    episodes = find_episodes(root)

    if not episodes:
        parser.error(f"no NPZ episodes found at {root}")

    result = inspect_group(
        "DATASET",
        episodes,
        args.seq_len,
        args.stride,
    )

    return 1 if result[1] else 0

if __name__ == "__main__":
    raise SystemExit(main())
