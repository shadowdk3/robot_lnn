from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ep_path = Path("/home/user/turlebot3_ws/src/robot_lnn/record_data/ep_001.npz")
with np.load(ep_path) as data:
    X, y = data["X"], data["y"]

t = np.arange(len(X))

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

# im = axes[0].imshow(X.T, aspect="auto", cmap="viridis")
im = axes[0].imshow(X.T, aspect="auto", cmap="viridis", vmin=-1.0, vmax=1.0)
axes[0].set_ylabel("Feature idx (0..20)")
axes[0].set_title(f"X & y Inspection: {ep_path.name}")
fig.colorbar(im, ax=axes[0], label="Value")

axes[1].plot(t, y[:, 0], label="cmd_v (y[:,0])")
axes[1].plot(t, X[:, 1], label="curr_v (X[:,1])", alpha=0.8)
axes[1].set_ylabel("Linear vel (m/s)")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

axes[2].plot(t, y[:, 1], label="cmd_w (y[:,1])")
axes[2].plot(t, X[:, 2], label="curr_w (X[:,2])", alpha=0.8)
axes[2].set_xlabel("Timestep")
axes[2].set_ylabel("Angular vel (rad/s)")
axes[2].legend(loc="upper right")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("inspect_ep_001.png", dpi=150)
plt.show()