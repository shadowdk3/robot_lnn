import numpy as np

# data = np.load("../record_data/ep_004.npz")
data = np.load("../record_data/lnn_data_smooth/ep_004_trimmed.npz")

y = data["y"]  # shape: (N, 2)
dy = np.diff(y, axis=0)  # 相鄰兩幀的變化量

print("y shape:", y.shape)
print("y min per col:", y.min(axis=0))
print("y max per col:", y.max(axis=0))
print("y mean per col:", y.mean(axis=0))
print("max |dy| per col:", np.max(np.abs(dy), axis=0))

# 假設 col 0 是速度相關量，看看絕對值很小的比例（例如 < 0.05）
near_zero = np.abs(y[:, 0]) < 0.05
print(f"near-zero frames on col 0: {near_zero.sum()} / {len(y)} ({near_zero.mean():.1%})")


"""
y shape: (331, 2)
y min per col: [ 0. -1.]
y max per col: [0.7 1. ]
y mean per col: [ 0.38746893 -0.02033207]
max |dy| per col: [0.12500003 0.2924923 ]
near-zero frames on col 0: 47 / 331 (14.2%)

# y shape: (331, 2)：共 331 筆時間步、2 個控制輸出維度
# 看起來像是已正規化或限幅後的 [linear_vel, angular_vel]，範圍分別落在 [0.0, 0.7] 與 [-1.0, 1.0]）。  
# y min / max per col：第 0 欄（線速度／推進量）在 [0.0, 0.7] 之間，沒有倒車負值，上限也很克制。
#                      第 1 欄（角速度／轉向指令）在 [-1.0, 1.0] 之間，左右轉都有對稱覆蓋，且均值 -0.0203 非常接近 0，符合 S 型左右彎道整體偏平衡的走法。
# max |dy| per col: [0.125, 0.2925]：相鄰兩幀之間第 0 欄最大變化量約 0.125、第 1 欄最大變化量約 0.2925（以 [-1, 1] 尺度來說屬於漸進調整，不是單步從 -1 跳到 +1 那種劇烈抖動）。near-zero frames on col 0: 47 / 331 (14.2%)：只有約 14.2%（47 幀）的 y[:, 0] < 0.05，代表超過 85% 的時間機器人都在穩定往前推進；這 47 幀多半集中在起步剛加速、S 彎切換或尾段接近終點減速的地方。

"""

