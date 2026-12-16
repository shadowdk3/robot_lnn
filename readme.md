# robot_lnn

This package records robot-navigation examples, trains a liquid neural network
(LNN) to imitate velocity commands, and runs the trained model as a ROS 2 node.

## Requirements

- ROS 2 and a built workspace containing `robot_lnn`
- A Python 3.12 environment with PyTorch, NumPy, and `ncps`
- A checkpoint at `src/robot_lnn/models/cfc_odom_scan.pt`

The installed ROS console script may use `/usr/bin/python3`, while PyTorch is
installed in `~/ros2_venv`. In that setup, expose the virtual environment's
packages to the ROS process with `PYTHONPATH`. Keep this command on one line:

```bash
export PYTHONPATH="/home/user/ros2_venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
```

Source ROS, activate the environment, add `PYTHONPATH`, then source the
workspace overlay. Replace `jazzy` if your ROS installation uses another
distro:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_venv/bin/activate
export PYTHONPATH="/home/user/ros2_venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
cd ~/turlebot3_ws
source install/setup.bash
```

## What the LNN does

The model is a Closed-form Continuous-time (CfC) recurrent neural network with
AutoNCP sparse wiring. It processes sensor measurements over time using a
hidden state, then predicts two velocity values:

- `linear.x`: forward velocity in m/s
- `angular.z`: yaw velocity in rad/s

At each training sample, the input contains 21 values:

```text
[dt, odom_linear_velocity, odom_angular_velocity,
 sector_0, sector_1, ..., sector_17]
```

The 18 LiDAR sectors contain normalized minimum distances. The training target
is the recorded command:

```text
[cmd_linear_velocity, cmd_angular_velocity]
```

Training is supervised imitation learning: the model sees the sensor values
and the command that was issued in that situation. The training script creates
20-sample windows, runs them through the CfC model, compares its predictions
with the recorded commands using Smooth L1 loss, and updates the weights with
AdamW. The best validation checkpoint is saved.

During controller inference, the node sends one sample at a time to the model
and carries the CfC hidden state (`hx`) forward between timer ticks. The
controller resets that state after a sensor timeout or a long control-loop
pause.

## Current controller and Nav2 relationship

The `lnn_controller` node currently:

- subscribes to `/scan` (`sensor_msgs/msg/LaserScan`) and `/odom`
  (`nav_msgs/msg/Odometry`);
- publishes `geometry_msgs/msg/TwistStamped` on `/cmd_vel`;
- runs at 10 Hz by default;
- loads `share/robot_lnn/models/cfc_odom_scan.pt`;
- clips output velocities and stops when sensor data becomes stale or the
  front obstacle guard is triggered.

The model was trained using recorded `/cmd_vel` commands, including commands
recorded while navigating with Nav2. However, the current 21 model inputs do
**not** include a goal or planned path. The model may imitate the recorded
behavior in similar situations, but it does not know which goal Nav2 is trying
to reach and is not guaranteed to navigate to arbitrary goals.

This node publishes velocity commands directly; it is not a Nav2 controller
plugin and does not receive Nav2's planned path or manage `NavigateToPose`
goals. Do not let Nav2, teleoperation, and this node publish competing
commands to the same `/cmd_vel` topic. For goal-aware Nav2 integration, the
training data and model inputs need path/goal information, and the LNN must be
integrated as the controller (or otherwise coordinated with Nav2).

## How the model predicts robot speed
The model learns which velocity a human operator used during previous situations.

```
LiDAR distance sectors
Odometry velocity
Time interval
        |
        v
20-step input sequence
        |
        v
CfC liquid neural network
        |
        v
AutoNCP sparse wiring
        |
        v
Linear output head
        |
        v
[cmd_v, cmd_w]
```

### One input step contains:

```
[dt, current_v, current_w, sector_0, ..., sector_17]
```

- dt: time from the previous sample
- current_v: robot linear speed from /odom
- current_w: robot angular speed from /odom
- sector_0 to sector_17: normalized LiDAR distances

### The model predicts:

```
cmd_v: target linear velocity in m/s
cmd_w: target angular velocity in rad/s
```

### During inference:

```
20 sensor samples
        |
        v
ObstacleCfCModel
        |
        v
[linear velocity, angular velocity]
        |
        v
Publish the result as geometry_msgs/msg/Twist
```

The controller learns from the collected human commands. It does not calculate collision avoidance using a fixed rule. It predicts velocity commands based on patterns learned from recorded episodes.

## Data collector

The data_collector node should:

1. Subscribe to /scan.
2. Convert LiDAR readings into 18 distance sectors.
3. Subscribe to /odom for current robot velocity.
4. Subscribe to /cmd_vel for the human-generated target velocity.
5. Collect one [dt, curr_v, curr_w, sector_0...sector_17] feature vector every 0.05 seconds.
6. Save the corresponding [cmd_v, cmd_w] target.
7. Continue until Ctrl+C.
8. Save the episode as record_data/ep_001.npz, ep_002.npz, and so on.
9. The saved format is:

```
X.shape = (number_of_steps, 21)
y.shape = (number_of_steps, 2)
```

Example:

```
X: [dt, curr_v, curr_w, 18 LiDAR sectors]
y: [cmd_v, cmd_w]
```

One important issue: standard TurtleBot3 teleoperation usually publishes `geometry_msgs/msg/Twist`, while the current collector subscribes to `TwistStamped`.
If `/cmd_vel` is a normal Twist topic, change:

```
from geometry_msgs.msg import Twist
```

and:

```
self.create_subscription(Twist, "/cmd_vel", self.cmd_cb, 10)
```

## Collected-data viewing script

`inspect_npz.py` should inspect and verify saved data:

- Print X and y shapes.
- Print their data types.
- Check for NaN or infinite values.
- Print the minimum and maximum values.
- Plot the recorded cmd_v and cmd_w.
- Plot the robot's current velocity.
- Plot a selected LiDAR episode.

`visual_data.py` can provide richer visualization:

- LiDAR distance sectors.
- Linear velocity over time.
- Angular velocity over time.
- Training targets versus current odometry.
- Episode length and signal ranges.

Typical run:

```
python3 scripts/inspect_npz.py record_data/ep_001.npz
python3 scripts/visual_data.py
```

## Training script

`scripts/train.py` should:

1. Find all record_data/ep_*.npz episodes.
2. Split episodes into training and validation sets.
3. Convert each episode into windows with 20 steps.
4. Load batches using DataLoader.
5. Send each input window to ObstacleCfCModel.
6. Calculate SmoothL1Loss.
7. Update model parameters with AdamW.
8. Calculate separate cmd_v and cmd_w MAE values.
9. Save the checkpoint with the lowest validation loss.
10. Save a training and validation graph.

```
colcon build --packages-select robot_lnn
source install/setup.bash
python3 src/robot_lnn/scripts/train.py
```

The main saved files will be:

```
runs/cfc_autoncp_best.pt
runs/loss_curve.png
```

## Run the controller

Start the simulation or robot and confirm the required sensor topics are
active. Ensure no other node is publishing competing commands to `/cmd_vel`.
Then, in a terminal with ROS, the virtual environment, `PYTHONPATH`, and the
workspace overlay sourced, run:

```bash
ros2 run robot_lnn lnn_controller
```

A successful checkpoint load looks like:

```text
[INFO] [LNN_controller]: Loaded cfc_odom_scan.pt on cuda @ 10.0 Hz
```

This confirms the checkpoint loaded and reports the selected device and
control frequency; it does not by itself confirm that sensor topics are
arriving or that the robot is moving.

The controller accepts ROS parameters. For example, start with conservative
limits in simulation and adjust them for the robot:

```bash
ros2 run robot_lnn lnn_controller --ros-args \
  -p control_hz:=10.0 \
  -p max_v:=0.15 \
  -p max_w:=0.5 \
  -p stop_dist:=0.22
```

Available parameters in the current controller:

| Parameter | Default | Purpose |
|---|---:|---|
| `control_hz` | `10.0` | Inference and command publication rate |
| `max_v` | `0.8` | Upper limit for forward linear velocity |
| `max_w` | `1.0` | Absolute angular velocity limit |
| `lidar_max_range` | `3.5` | LiDAR distance used for sector normalization |
| `stop_dist` | `0.22` | Front-obstacle guard threshold in meters |
| `sensor_timeout` | `0.5` | Age after which sensor data is treated as stale |
| `cmd_frame_id` | `base_link` | `TwistStamped` command frame |

The default speed limits are parameters, not validated safety ratings. Set
limits appropriate for your platform and test in simulation before using a
physical robot.



To reduce the linear-velocity error, I’d try these in order:

Find where the error happens. The plots look fairly close during steady speeds; the bigger differences appear around starts, stops, and speed changes. Compare cmd_v errors separately for transitions and steady sections. If the error is mostly a delay, adding more epochs probably won’t fix it.

Align training and evaluation. train.py trains on 20-step windows with a fresh hidden state, while eval_rollout.py carries state across the episode. Make those behaviors consistent before comparing model changes.

Improve command/sensor timing. The collector samples the latest /scan, /odom, and /cmd_vel independently. If those messages arrive at different times, the training pair may associate a command with slightly stale sensor data. Record timestamps and pair measurements closely in time.

Give the model path context. The current goal features are distance and final-yaw error; they don’t describe the planned route. Nav2’s forward speed depends on path curvature and obstacles. A lookahead point from the Nav2 plan, expressed in the robot frame, could help. Add it consistently to collection, training, evaluation, and inference, then retrain.

Collect more varied examples. Include straight driving, curves, obstacle approaches, deceleration, and goal arrival. Check that the dataset isn’t dominated by one speed pattern. Keep whole episodes separated between training, validation, and your separate test set.

Only then tune the loss. If cmd_v remains worse, try giving its loss a bit more weight, but compare against the existing loss on validation data. Don’t repeatedly tune against the test episodes.

Don’t clip the distance or heading features to zero inside Nav2’s goal tolerance; retain the measurements and check that the recorded velocity targets show the desired stopping behavior.

train with goal:
- arr ahead 

ep001, ep002: s-partten forward 
ep003, ep004: s-partten reverse
ep005, ep006: wall follow forward
ep007, ep008: wall follow reverse
ep009, ep010: simple 8-partten forward
ep011, ep012: simple 8-partten reverse

從影片（00:05 下達綠色目標箭頭後到 01:08）可以看出幾個明顯現象：前期機器人有朝右側／東側路徑移動，但在靠近圓柱障礙物與目標區域（約 00:19 之後）出現貼近障礙物轉向、在障礙物之間繞圈／來回修正、速度與轉向不夠果斷、終點未能俐落收斂停住的情況，且轉向過程中 AMCL 綠點粒子雲也有明顯擴散。要讓模型從「能動」變成「穩健好用」，建議把 Eval（評估） 與 改善 分成兩個層次來做。一、 怎麼 Eval 模型（離線 + 線上雙軌）1. 離線評估（確認模型本身學得對不對）分區誤差（別只看整趟平均）： 把驗證集拆成「直線巡航」、「彎道／繞障」、「接近終點（dist < 0.8 m）」三段，分別算 cmd_v 與 cmd_w 的 MAE / RMSE。很多模型整體誤差看起來不錯，但一到「繞障」或「快到終點」誤差就暴增。動作平滑度（Smoothness）： 算預測輸出的一階差分標準差（$\Delta v$、$\Delta w$）與高頻震盪比例，對照示範資料的平滑度，確認有沒有把訓練時的 smoothness_weight 效果真的學出來。特徵分佈檢查（OOD 檢查）： 統計推論時這 32 維輸入的 min / max / 分位數，比對訓練集分佈；只要 goal_heading、lookahead 或某幾個 LiDAR sector 超出訓練範圍，CfC 輸出就容易變怪。2. 線上閉迴路評估（確認實際跑起來穩不穩）每次改權重或參數，固定一組測試起點／終點（例如 5～10 個不同方向與穿過障礙物的 goal），記錄同一組指標：成功率（Success Rate）： 能在時限內進入 goal_tolerance 且安全停下，且沒有撞到障礙物的比例。安全介入率（Safety Trigger Rate）： 觸發 front_min_m < stop_dist 急停／避障覆寫的次數與佔比（介入越少，代表模型本身越能提前閃開）。軌跡品質： 實際走過的總路徑長度、與 Nav2 /plan 的橫向偏差，以及在終點附近是否出現繞圈／震盪。定位健康度： 觀察轉向時 /amcl_pose 與粒子雲是否跳動；定位一飄，相對目標與 lookahead 特徵就會跟著失真。二、 怎麼針對性改善1. 補齊「邊界與終點」資料，緩解 Covariate Shift純模仿學習（Behavior Cloning）最怕機器人一旦偏離示範軌跡，就進入訓練集沒看過的狀態（例如離障礙物太近、角度斜著對準目標、或快到終點卻還沒對正）。針對性補資料： 多錄幾段「貼近圓柱繞行」、「窄通道轉彎」、「接近目標點減速停車」的 episode，特別留意錄製時目標點附近示範指令是否乾淨。資料清理： 檢查 data_collector 錄到的 X 與 y 是否有 NaN/Inf、目標切換瞬間的跳變，或 Nav2 卡住時原地抖動的片段。2. 檢查 32 維特徵在「靠近障礙物與終點」的邊界行為Lookahead 在終點附近的表現： 當機器人快到 goal、剩餘路徑不到 1.0 m 時，0.6 m 或 1.0 m 的前瞻點若被 clamp 或跳到終點同一側，可能造成 heading 突然翻轉，讓機器人在終點旁打轉。歸一化尺度一致性： 確認 max_range、goal_max_dist、lookahead_max_dist 在訓練與推論完全一致，且角度特徵沒有在 $\pm\pi$ 邊界發生未處理的跳躍。3. 強化控制層與終點收斂邏輯終點附近降速／收斂保護： 在 goal_dist_m 降到某個門檻（例如 0.35 m）時，若模型仍給較高線速或持續轉向，可適度限制最大線速或平滑 cmd_w，避免衝過頭再繞回來。轉向速度上限（max_w）與 hx 重置： 影片中轉向幅度偏急時容易帶動定位誤差變大；可先適度調低 max_w 做對照測試，並確認每次新 goal 都確實重置 self.hx = None。4. 先穩住定位，再看控制器如果轉向時 AMCL 粒子明顯散開或 /amcl_pose 延遲／跳動，建議先檢查模擬時間（use_sim_time）與 AMCL 運動／感測雜訊參數；定位穩了之後再評測 LNNController，才不會把定位抖動誤判成模型控制不穩。建議下一步怎麼做你可以先在 _control_loop 加上簡易 CSV 紀錄（把每次的 goal_dist_m、front_min_m、raw_v、raw_w、cmd.linear.x、cmd.angular.z 存下來），跑一趟影片裡的同一個 goal 並把數據貼出來，我們就能直接看出到底是模型預測本身偏了、接近終點時特徵跳變，還是安全／定位層在拉扯。你想先從加上 CSV 推論紀錄與離線／線上指標清單開始，還是先檢查終點附近與 lookahead 的特徵計算細節？


建議怎麼系統性測試這個 Model？建議分 4 步來測，把「模型能力」、「安全防撞」、「定位準度」拆開看，才不會改了半天不知道是哪一層在影響：固定場景「對照矩陣」（每次只改一個變數）在同一個 Gazebo 地圖裡固定 3～4 組典型測試點（每組跑 3 次，避免單次隨機）：直線無遮蔽： 測基本循跡、速度平滑度與到點停車（<= goal_tolerance）是否乾脆。單一圓柱偏心繞行： 圓柱放在起終點連線偏側，測模型是「提前平滑繞過」還是「硬衝到近距離才轉」。雙圓柱／窄通道穿越： 測側前緣 clearance 與轉向震盪。近距離突發遮蔽／斜角逼近： 測 slowdown_dist 與 stop_dist 能不能在不擦撞的前提下把速度壓下來。做 3 組消融對照（Ablation）對照 A（純模型 + 基本終點停車）： 只留 goal_tolerance 停機與 max_v／max_w 上限，看模型本身在沒有人工避障干預下會不會撞。對照 B（模型 + 提早減速區 + stop_dist）： 比較加上 slowdown_dist（如 0.85 m）與 stop_dist（如 0.32 m）後的撞擊率與完成時間。對照 C（調低 max_v / max_w）： 例如把 max_v 從 0.8 降到 0.30、max_w 降到 0.75，觀察是否更少貼障與更少 AMCL 跳動。離線特徵與輸入分佈檢查（抓 OOD）把跑仿真時錄下的 32 維特徵 X 跟訓練集 .npz 的 X 做對比：檢查推論時 min(sectors)、goal_heading、lookahead（0.3m / 0.6m / 1.0m）是否常落在訓練集沒看過的區間。特別檢查 front_min_m 在 0.4m～0.8m 且 goal_dist_m 在 0.5m～1.5m 同時出現時，模型預測的 (v, w) 是否合理。每次測試記錄 4 個量化指標無碰撞抵達率： 既沒撞到障礙物（或觸發急停），又成功停在 goal_tolerance 內的比例。最小障礙物距離（min_clearance）： 整趟過程中離任何障礙物的最近距離（看安全餘裕）。指令平滑度（$\Delta v$、$\Delta w$ 的標準差）： 評估 smoothness 表現與有沒有高頻來回抖動。急停／降速介入次數： 統計有多少比例的 step 被 guard 覆寫。


做最小 MVP（Minimum Viable Product）的核心原則只有一句：先拿掉干擾、鎖住安全底線，只求在「定位穩、速度低、有終點停車」的條件下跑通一條乾淨路線，不要一開始就追求高速全場繞障或重訓模型。

以下是建議的 5 個步驟：
第 1 步：把控制參數鎖在「低速、安全、可控」

先把目前節點裡容易放大誤差與撞擊的參數收斂成一組保守基準：

    max_v：先設 0.22～0.25 m/s（不要用 0.8 m/s）。

    max_w：先設 0.60～0.70 rad/s（減少急轉帶來的 AMCL 粒子擴散）。

    stop_dist：設到略高於目前觸底的 0.42 m（例如 0.45 m），避免車頭已經很近還在往前推。

    goal_tolerance：維持 0.18 m 左右，到了就立刻發布零速指令並重置 self.hx = None。

第 2 步：在 _control_loop 只留 3 層最精簡的保護邏輯

不要堆複雜規則，只保留 MVP 必備的三件事：

    缺料／逾時保護：scan、odom、robot_pose、goal_xy、plan 缺一不推論；感測器逾時就停機並清 self.hx = None。

    到點停機：goal_dist_m <= goal_tolerance 時直接停機（_publish_stop()）並重置 self.hx = None，不再讓模型在終點旁亂轉。

    近障減速與急停：front_min_m < stop_dist 時 linear.x = 0.0 並給轉向；介於 stop_dist 與 slowdown_dist（例如 0.75 m）之間時，按比例壓低線速上限。

第 3 步：先在「開闊短直線（約 1.0～1.5 m）」驗證閉迴路

出發前先做環境與定位確認：

    確認 Gazebo /clock 正常，啟動時帶上 -p use_sim_time:=true。

    在 RViz 用 2D Pose Estimate 設好初始位姿，確認雷射紅點貼合牆壁、粒子雲集中，再下達一個正前方開闊、無圓柱擋路的短目標。

    觀察這趟是否能穩穩走過去、在終點停住、goal_dist_m 單調下降而不回升。

第 4 步：再加「單一障礙物偏側繞行」當作 MVP 驗收關卡

直線跑穩之後，只挑一顆偏側圓柱（不要一次穿過圓柱群）：

    觀察機器人能不能在靠近前減速、平滑繞過、並抵達終點停下。

    每次只改一個參數（例如 max_v 或 slowdown_dist），並保留一份 CSV log 做對照。

第 5 步：用「3 條硬指標」決定下一步要不要加資料或重訓

跑完上述 MVP 測試後，只看這三件事做決策：

    定位會跳／粒子散開：先調 AMCL 或檢查模擬時間與 TF，先別急著改模型。

    定位很穩，但模型仍一直往障礙物靠或偏航：再用 data_collector 補錄幾段「平順循跡＋安全繞行」的軌跡做微調。

    能穩穩走完直線與單一繞障並停下：MVP 成立，之後再逐步放寬速度與測試更複雜的多障礙場景。

你想先從哪一步動手——直接改好精簡版的 _control_loop 程式碼，還是先用你現有程式跑一趟 1.0～1.5 m 的開闊短直線看基準表現？