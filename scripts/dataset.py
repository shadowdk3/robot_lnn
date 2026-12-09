from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class EpisodeWindowDataset(Dataset):
    """Sliding-window sequence dataset over per-episode .npz files.

    Each episode contains:
      X: (L, 23) float32 -> [dt, curr_v, curr_w, sector_0..sector_17, dist_norm, head_norm]
      y: (L, 2)  float32 -> [cmd_v, cmd_w]

    Returns windows of shape:
      x_win: (T, 23) float32
      y_win: (T, 2)  float32 (sequence-to-sequence targets)
      y_last: (2,)   float32 (final-step target, if needed)
    """

    def __init__(
        self,
        episode_paths: list[Path],
        seq_len: int = 20,
        stride: int = 1,
    ) -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if stride < 1:
            raise ValueError("stride must be >= 1")

        self.seq_len = seq_len
        self.stride = stride
        self.episodes: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.index_map: list[tuple[int, int]] = []  # (ep_idx, start_step)

        for path in episode_paths:
            with np.load(path) as data:
                x_arr = np.asarray(data["X"], dtype=np.float32)
                y_arr = np.asarray(data["y"], dtype=np.float32)

            ep_len = x_arr.shape[0]
            if ep_len < seq_len:
                continue

            ep_idx = len(self.episodes)
            self.episodes.append((torch.from_numpy(x_arr), torch.from_numpy(y_arr)))

            for start in range(0, ep_len - seq_len + 1, stride):
                self.index_map.append((ep_idx, start))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ep_idx, start = self.index_map[idx]
        end = start + self.seq_len
        x_ep, y_ep = self.episodes[ep_idx]
        x_win = x_ep[start:end]
        y_win = y_ep[start:end]
        return x_win, y_win, y_win[-1]