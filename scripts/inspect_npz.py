from pathlib import Path
import numpy as np

record_dir = Path("/home/user/turlebot3_ws/src/robot_lnn/record_data")
episode_paths = [record_dir / f"ep_{i:03d}.npz" for i in range(1, 16)]

valid_episodes = []
invalid_episodes = []

for path in episode_paths:
    if not path.exists():
        invalid_episodes.append((path.name, ["missing file"]))
        continue

    reasons = []
    try:
        with np.load(path, allow_pickle=True) as data:
            keys = set(data.files)
            if not {"X", "y"}.issubset(keys):
                reasons.append(f"missing keys, found {sorted(keys)}")
                invalid_episodes.append((path.name, reasons))
                continue

            X = data["X"]
            y = data["y"]
    except Exception as exc:
        invalid_episodes.append((path.name, [f"load error: {exc}"]))
        continue

    if X.ndim != 2 or X.shape[1] != 21 or X.shape[0] < 2:
        reasons.append(f"bad X shape {X.shape}")
    if y.ndim != 2 or y.shape[1] != 2 or y.shape[0] != X.shape[0]:
        reasons.append(f"bad y shape {y.shape}")
    if X.dtype != np.float32 or y.dtype != np.float32:
        reasons.append(f"dtypes X={X.dtype}, y={y.dtype}")
    if not np.isfinite(X).all():
        reasons.append("non-finite values in X")
    if not np.isfinite(y).all():
        reasons.append("non-finite values in y")

    if not reasons:
        dt = X[:, 0]
        if (dt <= 0).any() or dt.max() > 0.5:
            reasons.append(f"unusual dt range [{dt.min():.4f}, {dt.max():.4f}]")
        if np.allclose(y, 0.0, atol=1e-6):
            reasons.append("y is all zeros")

    if reasons:
        invalid_episodes.append((path.name, reasons))
    else:
        valid_episodes.append(path)
        print(
            f"[OK] {path.name}: steps={len(X)}, "
            f"dt=[{X[:,0].min():.3f}, {X[:,0].max():.3f}], "
            f"v=[{y[:,0].min():.2f}, {y[:,0].max():.2f}] (mean {y[:,0].mean():.2f}), "
            f"w=[{y[:,1].min():.2f}, {y[:,1].max():.2f}] (mean {y[:,1].mean():.2f})"
        )

print(f"\nSummary: {len(valid_episodes)}/15 valid, {len(invalid_episodes)} flagged")
for name, reasons in invalid_episodes:
    print(f"  [FLAG] {name}: {', '.join(reasons)}")