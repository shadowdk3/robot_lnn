from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class EpisodeWindowDataset(Dataset):
    """Sliding-window sequence dataset over per-episode .npz files.

    Each episode contains:
      X: (L, F) float32 -> per-step observations (e.g., dt, kinematics, sectors, goal features)
      y: (L, O) float32 -> control targets
  
    Returns windows of shape:
      x_win:  (T, F) float32  (input sequence window)
      y_win:  (T, O) float32  (sequence-to-sequence targets for CfC training)
      y_last: (O,)   float32  (final-step target, if needed)
      
    where:
          F = in_features
          O = out_features
    """

    def __init__(
        self,
        episode_paths: list[Path],
        seq_len: int = 20,
        stride: int = 1,
        in_features: int = 32,
        out_features: int = 2,
    ) -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if stride < 1:
            raise ValueError("stride must be >= 1")

        self.seq_len = seq_len      # Store window length
        self.stride = stride        # Store window stride
        self.episodes: list[tuple[torch.Tensor, torch.Tensor]] = []     # Cache loaded (X, y) episode tensors
        self.index_map: list[tuple[int, int]] = []                      # Map flat sample index -> (episode_idx, start_step)

        for path in episode_paths:
            with np.load(path) as data:
                x_arr = np.asarray(data["X"], dtype=np.float32)
                y_arr = np.asarray(data["y"], dtype=np.float32)

            # Enforce 2D (timesteps, features) layout
            if x_arr.ndim != 2 or y_arr.ndim != 2:
                raise ValueError(
                    f"Expected 2D X and y in {path}; got X={x_arr.shape}, y={y_arr.shape}"
                )
            # Ensure every timestep has a matching target
            if x_arr.shape[0] != y_arr.shape[0]:
                raise ValueError(
                    f"Length mismatch in {path}: X has {x_arr.shape[0]} rows, y has {y_arr.shape[0]}"
                )
                
            # Validate the expected number of input features and output targets.
            if x_arr.shape[1] != in_features:
                raise ValueError(
                    f"Expected {in_features} input features in {path}; got {x_arr.shape[1]}"
                )

            if y_arr.shape[1] != out_features:
                raise ValueError(
                    f"Expected {out_features} output features in {path}; got {y_arr.shape[1]}"
                )

            # Reject invalid numerical values before creating tensors.
            if not np.isfinite(x_arr).all():
                raise ValueError(f"X contains NaN or Inf in {path}")

            if not np.isfinite(y_arr).all():
                raise ValueError(f"y contains NaN or Inf in {path}")
                
            # Total number of timesteps in this episode
            ep_len = x_arr.shape[0]
            # Skip episodes shorter than one window so slicing stays within bounds.
            if ep_len < seq_len:
                continue

            # Index this episode will occupy in self.episodes
            ep_idx = len(self.episodes)
            # Store zero-copy tensors
            self.episodes.append((torch.from_numpy(x_arr), torch.from_numpy(y_arr)))

            # Build sliding windows [start, start + seq_len) without crossing episode boundaries.
            for start in range(0, ep_len - seq_len + 1, stride):
                # Register valid window anchor
                self.index_map.append((ep_idx, start))

        # Ensure at least one valid sequence was generated.
        if not self.index_map:
            raise ValueError(
                "No valid sequences generated. "
                "Check episode lengths and seq_len."
            )
    
    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: # Fetch one window
        ep_idx, start = self.index_map[idx]  # Look up episode index and starting timestep
        end = start + self.seq_len  # Compute exclusive end timestep
        x_ep, y_ep = self.episodes[ep_idx]  # Retrieve cached episode tensors
        x_win = x_ep[start:end]  # Slice input window of shape (T, F)
        y_win = y_ep[start:end]  # Slice target window of shape (T, 2)
        return x_win, y_win, y_win[-1]  # Return input window, full target window, and final-step target