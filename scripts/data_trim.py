import numpy as np

src_path = "../record_data/ep_004.npz"
dst_path = "../record_data/lnn_data_smooth/ep_004_trimmed.npz"

data = np.load(src_path)
X = data["X"]
y = data["y"]

# 找到最後一個「非零動作」的索引（任一維度絕對值 >= 0.05）
active_mask = (np.abs(y[:, 0]) >= 0.05) | (np.abs(y[:, 1]) >= 0.05)
last_active_idx = int(np.where(active_mask)[0][-1])

# 保留到 last_active_idx + 1（對 ep_003 來說就是 [:284]，去掉後面 47 幀純 [0., 0.]）
end_idx = 290
# end_idx = last_active_idx + 1

X_trim = X[:end_idx]
y_trim = y[:end_idx]

np.savez(dst_path, X=X_trim, y=y_trim)
print(f"Original length: {len(y)} -> Trimmed length: {len(y_trim)} (cut_idx={end_idx})")
print("Last 3 y frames after trim:\n", y_trim[-3:])