import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def summarize_jitter(name: str, pred: np.ndarray) -> None:
    dv = np.diff(pred[:, 0])
    dw = np.diff(pred[:, 1])
    print(
        f"{name:10s} | "
        f"dv_std={np.std(dv):.5f} dv_max={np.max(np.abs(dv)):.4f} | "
        f"dw_std={np.std(dw):.5f} dw_max={np.max(np.abs(dw)):.4f}"
    )


def plot_diff_and_zoom(
    ep_name: str,
    y_arr: np.ndarray,
    preds: dict[str, np.ndarray],
    zoom_start: int,
    zoom_end: int,
    out_path: Path,
) -> None:
    labels = list(preds.keys())
    base_label = labels[0]
    base_pred = preds[base_label]

    steps = np.arange(len(base_pred))
    z_start = max(0, zoom_start)
    z_end = min(len(base_pred), zoom_end)
    z_steps = np.arange(z_start, z_end)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=False)

    # 1. 全段角速度差值（相對於第一個模型，看得更清楚細微偏差與抖動）
    for lbl in labels[1:]:
        diff_w = preds[lbl][:, 1] - base_pred[:, 1]
        axes[0].plot(steps, diff_w, label=f"({lbl}) - ({base_label}) cmd_w", alpha=0.9)
    axes[0].axhline(0.0, color="gray", linestyle=":", linewidth=1)
    axes[0].set_title(f"{ep_name}: Model Differences & Zoomed Window [{z_start}:{z_end}]")
    axes[0].set_ylabel("Delta cmd_w (rad/s)")
    axes[0].set_xlabel("Timestep (full episode)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    # 2. 局部放大 cmd_v
    axes[1].plot(z_steps, y_arr[z_start:z_end, 0], label="Target cmd_v", linewidth=1.8)
    for lbl, p in preds.items():
        axes[1].plot(z_steps, p[z_start:z_end, 0], "--", label=f"{lbl} cmd_v", alpha=0.9)
    axes[1].set_ylabel("Zoom cmd_v (m/s)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    # 3. 局部放大 cmd_w
    axes[2].plot(z_steps, y_arr[z_start:z_end, 1], label="Target cmd_w", linewidth=1.8)
    for lbl, p in preds.items():
        axes[2].plot(z_steps, p[z_start:z_end, 1], "--", label=f"{lbl} cmd_w", alpha=0.9)
    axes[2].set_xlabel(f"Timestep (zoomed {z_start}..{z_end})")
    axes[2].set_ylabel("Zoom cmd_w (rad/s)")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze subtle differences and jitter across models.")
    parser.add_argument(
        "--preds-files",
        nargs="+",
        type=Path,
        required=True,
        help="Paths to preds_*.npz files",
    )
    parser.add_argument(
        "--names",
        nargs="+",
        type=str,
        default=None,
        help="Labels matching --preds-files",
    )
    parser.add_argument(
        "--test-episodes",
        nargs="+",
        type=Path,
        required=True,
        help="Paths to test episode .npz files (e.g., ep_018.npz ep_019.npz)",
    )
    parser.add_argument("--zoom-start", type=int, default=80)
    parser.add_argument("--zoom-end", type=int, default=160)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/eval_compare/diff_analysis"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.names is not None and len(args.names) != len(args.preds_files):
        raise ValueError("--names must match --preds-files length")

    labels = (
        args.names
        if args.names is not None
        else [p.stem.replace("preds_", "") for p in args.preds_files]
    )
    loaded_preds = {lbl: dict(np.load(p)) for lbl, p in zip(labels, args.preds_files)}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for ep_path in args.test_episodes:
        ep_name = ep_path.name
        with np.load(ep_path) as data:
            y_arr = np.asarray(data["y"], dtype=np.float32)

        ep_preds: dict[str, np.ndarray] = {}
        print(f"=== {ep_name} ===")
        for lbl in labels:
            if ep_name not in loaded_preds[lbl]:
                raise KeyError(f"{ep_name} not found inside preds file for '{lbl}'")
            p = np.asarray(loaded_preds[lbl][ep_name], dtype=np.float32)
            ep_preds[lbl] = p
            summarize_jitter(lbl, p)

        # 印出最大與平均兩兩差異
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a, b = labels[i], labels[j]
                diff = np.abs(ep_preds[a] - ep_preds[b])
                print(
                    f"  diff |{a} - {b}|: "
                    f"mean_v={np.mean(diff[:, 0]):.5f} max_v={np.max(diff[:, 0]):.4f} | "
                    f"mean_w={np.mean(diff[:, 1]):.5f} max_w={np.max(diff[:, 1]):.4f}"
                )

        out_fig = args.out_dir / f"diff_zoom_{ep_path.stem}.png"
        plot_diff_and_zoom(ep_name, y_arr, ep_preds, args.zoom_start, args.zoom_end, out_fig)
        print(f"Saved: {out_fig}\n")


if __name__ == "__main__":
    main()