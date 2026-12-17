import numpy as np

data = np.load("../record_data/ep_013.npz")
# data = np.load("../record_data/lnn_data_smooth/ep_009_trimmed.npz")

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

nz_indices = np.where(near_zero)[0]
runs = []
if len(nz_indices) > 0:
    start = prev = int(nz_indices[0])
    for idx in nz_indices[1:]:
        idx = int(idx)
        if idx == prev + 1:
            prev = idx
        else:
            runs.append((start, prev, prev - start + 1))
            start = prev = idx
    runs.append((start, prev, prev - start + 1))

# 2. 最後一個「非零動作」（任一維度 >= 0.05）
active_mask = (np.abs(y[:, 0]) >= 0.05) | (np.abs(y[:, 1]) >= 0.05)
active_indices = np.where(active_mask)[0]

print("\n--- Trim Recommendation ---")
if len(active_indices) == 0:
    print("All frames are near-zero (< 0.05); no active trajectory found.")
else:
    last_active_idx = int(active_indices[-1])
    end_idx_active = last_active_idx + 1
    trailing_after_active = len(y) - end_idx_active

    # 檢查尾端是否有一整段連續 near-zero col 0（例如尾端低速收尾 / 停靠）
    tail_nz_start = None
    if runs and runs[-1][1] == len(y) - 1:
        tail_nz_start = runs[-1][0]

    print(f"Last active frame (|y| >= 0.05): idx={last_active_idx}, y={y[last_active_idx]}")
    print(f"Trailing frames after last active frame: {trailing_after_active} (suggest keep [: {end_idx_active}])")

    if tail_nz_start is not None and tail_nz_start < last_active_idx:
        tail_nz_len = len(y) - tail_nz_start
        print(
            f"Detected trailing near-zero col-0 block from idx={tail_nz_start} to {len(y)-1} "
            f"({tail_nz_len} frames). If you also want to drop low-speed tail convergence, "
            f"consider [: {tail_nz_start}] instead of [: {end_idx_active}]."
        )
    elif trailing_after_active == 0 and near_zero.mean() <= 0.10:
        print("No obvious trailing dead frames and low near-zero ratio -> trimming is likely not needed.")
        
"""

怎麼看這段輸出的「何時該 trim」？

    尾端有連續 [0., 0.] 或極小指令（trailing_after_active > 0）：代表機器人已經停下來或收尾完畢，建議用 [: last_active_idx + 1] 把結尾無效幀切掉，避免模型過度學習停靠行為。

    尾端出現一段連續低線速但仍在微調／轉向（tail_nz_start < last_active_idx）：就像前面 ep_003 在 311..396 有一整段尾端低速／收尾幀，你可以比較 [: tail_nz_start]（只留純行進段）與 [: last_active_idx + 1]（留到最後一個活躍動作），挑符合你訓練分佈的切點。

    尾端沒有多餘停頓且近零線速比例很低（例如 < 10%）：代表整段已經很乾淨，通常不用再額外裁切。
    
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

