# robot_lnn

robot_lnn is a ROS 2 package for recording Nav2 navigation data in the TurtleBot3 simulation environment, training a liquid neural network (LNN), and deploying the trained model to predict TurtleBot3 velocity commands.

## Demo

Watch a simple lnn model simulation

![lnn_model_simple_demo](./reference/lnn_model_simple_demo.mp4)

The package:

- records `/scan`, `/odom`, `/amcl_pose`, `/goal_pose`, `/plan`, and
  `/cmd_vel` (with optional CSV export)
- converts those messages into a fixed 32-value model input
- validates episode integrity and split leakage before training
- trains a Closed-form Continuous-time (CfC) liquid neural network with AutoNCP wiring
- evaluates sliding-window predictions (MAE/RMSE and per-sample CSV exports)
- runs the trained model as `lnn_controller` publishes `TwistStamped` commands on `/cmd_vel`

The model learns to imitate the Nav2 command recorded in each situation. It
does not calculate a Nav2 path or use a fixed obstacle-avoidance rule.

## 1. Environment setup

The ROS console script may use `/usr/bin/python3`, while PyTorch is installed
in `~/ros2_venv`. Before running the controller, expose the virtual
environment's packages to ROS:

```bash
export PYTHONPATH="/home/user/ros2_venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
```

Source ROS, activate the virtual environment, and source the workspace:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_venv/bin/activate
export PYTHONPATH="/home/user/ros2_venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
cd ~/turlebot3_ws
source install/setup.bash
```

Replace `jazzy` if your ROS distribution is different.

## 2. Build the package

From the workspace root:

```bash
cd ~/turlebot3_ws
colcon build --packages-select robot_lnn
source install/setup.bash
```

## 3. Run the LNN controller

Start the TurtleBot3 simulation or robot, Nav2, localization, and the required
topics first. The controller needs:

- `/scan`
- `/odom`
- `/amcl_pose`
- `/goal_pose`
- `/plan`

Then run:

```bash
ros2 run robot_lnn lnn_controller --ros-args \
  -p use_sim_time:=true \
  -p max_v:=0.6 \
  -p max_w:=0.8 \
  -p stop_dist:=0.45 \
  -p goal_tolerance:=0.18
```

For a real robot, remove `use_sim_time:=true` and choose safe velocity and
distance limits for that robot.

The controller uses a checkpoint from `robot_lnn/models`. The default
checkpoint is `cfc_autoncp_best_straight_only.pt`. To choose another checkpoint:

```bash
ros2 run robot_lnn lnn_controller --ros-args \
  -p ckpt_path:=/home/user/turlebot3_ws/src/robot_lnn/models/your_model.pt
```

## 4. How the model input is made

Each 20 Hz sample contains 32 values:

```text
X = [
  dt,
  odom_linear_velocity,
  odom_angular_velocity,

  sector_0, sector_1, ..., sector_17,

  goal_distance_normalized,
  goal_heading_normalized,

  lookahead_0.3m_x,
  lookahead_0.3m_y,
  lookahead_0.3m_heading,

  lookahead_0.6m_x,
  lookahead_0.6m_y,
  lookahead_0.6m_heading,

  lookahead_1.0m_x,
  lookahead_1.0m_y,
  lookahead_1.0m_heading
]
```

The input is stored as:

```text
X.shape = (number_of_samples, 32)
```

The model output is:

```text
y = [cmd_linear_velocity, cmd_angular_velocity]
```

or:

```text
[linear.x, angular.z]
```

### Why each feature is used

| Input | Why it is useful |
|---|---|
| `dt` | Gives the time between samples. |
| `odom_linear_velocity` | Shows the robot's current forward speed. |
| `odom_angular_velocity` | Shows the robot's current turning speed. |
| 18 LiDAR sectors | Describe nearby obstacles around the robot. |
| Goal distance | Shows how far the robot is from the selected goal. |
| Goal heading | Shows the goal orientation relative to the robot yaw. |
| 0.3 m lookahead point | Shows the immediate direction of the Nav2 path. |
| 0.6 m lookahead point | Shows the path direction slightly farther ahead. |
| 1.0 m lookahead point | Shows the longer-term path direction and curve. |

The lookahead points are transformed from the map frame into the robot frame.
The model therefore sees the path as:

```text
x = forward
y = left/right
heading = path direction relative to robot yaw
```

This is more useful than giving the whole Nav2 costmap to the network.

### Optional CSV export

CSV output is disabled by default (save_csv:=false).

```
ros2 run robot_lnn data_collector --ros-args -p save_csv:=true
```

ep_XXX.csv containing:

- stamp_sec, 
- dt
- pose_x
- pose_y
- pose_yaw
- goal_dist_m
- front_min_m
- curr_v
- curr_w
- cmd_v
- cmd_w
- f0..f31 

## 5. Simple LNN training picture

```text
Recorded Nav2 episode
        |
        |  /scan /odom /amcl_pose /goal_pose /plan /cmd_vel
        v
32-value feature vector at every 20 Hz sample
        |
        v
20-sample time window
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
Predicted [linear.x, angular.z]
        |
        | compare with recorded Nav2 command
        v
Smooth L1 loss + AdamW update
```

## 6. How training works

Training is **supervised imitation learning**:

1. The collector records the robot's sensor and goal/path features.
2. The target is the Nav2 command issued at the same moment.
3. The script creates 20-sample windows.
4. The CfC model reads each window and predicts two velocity values.
5. The prediction is compared with the recorded Nav2 command.
6. The model weights are updated so the prediction becomes closer to Nav2.
7. The checkpoint with the lowest validation loss is saved.

The model has a hidden state, so it can remember recent motion. The state
allows the network to use time history instead of treating every sensor sample
as an isolated case.

## 7. Record training data

Start the TurtleBot3 Gazebo simulation and Nav2 with the collection launch file:

```bash
ros2 launch robot_lnn sim_nav2.launch.py
```

This launch file starts the TurtleBot3 world and the Nav2 stack. It also uses
the normal TurtleBot3 controller output so that the collector can record the
Nav2 command as the training target.

In another terminal, source the workspace and run the collector:

```bash
ros2 run robot_lnn data_collector
```

Send Nav2 goals and let the robot navigate. Stop the collector with Ctrl+C,
then the node saves the episode as:

```text
src/robot_lnn/record_data/ep_001.npz
src/robot_lnn/record_data/ep_002.npz
```

## 8. Train the model

The current training configuration expects 32 input features:

```bash
cd ~/turlebot3_ws
python src/robot_lnn/scripts/train.py
```

The training script:

- reads `record_data/lnn_data_smooth` or the folder configured by
  `TrainConfig.record_dir`;
- separates complete episodes into training and validation sets;
- creates 20-step sequence windows;
- saves the best checkpoint in `runs/`;

After training, copy the new checkpoint to the package's `models` folder:

```bash
cp src/robot_lnn/runs/cfc_autoncp_best.pt \
   src/robot_lnn/models/cfc_goal_best.pt
```

## 9. Controller parameters

### Control & safety behavior

- **Stateful obstacle avoidance (`AVOID_TURN`)**: Latches turn direction from left/right LiDAR clearance when `front_min_m < stop_dist`, transitions to `AVOID` once front clearance recovers (`stop_dist + 0.25 m`), and times out back to `NORMAL` after `3.0 s`.
- **Yaw alignment & stall recovery (`ALIGN_YAW` / `TURN_ASSIST`)**: Pivots in place to `goal_yaw` (capped at `min(max_w, 0.55)`), resets `angular.z` and `prev_cmd_w` after 12 stalled ticks (~`0.6 s` at 20 Hz) to prevent lockup, and assists when `|yaw_err| > 110°` or forward velocity stalls for ~`1.5 s`.
- **Output guard & smoothing**: Rejects `NaN`/`Inf` model outputs (resets `hx` and stops) and rate-limits angular commands with `_smooth_w`.
- **Logging & debug cloud**: Writes `goal_events_*.log` and `control_log_*.csv` (flushed every 20 rows, including pose and LiDAR JSON fields), and publishes `/lnn/lidar_sector_points` (`sensor_msgs/msg/PointCloud2`) for RViz inspection.

### Parameters

| Parameter | Default | Meaning |
|---|---:|---|
| `goal_tolerance` | `0.25` | Smoothed distance threshold (`m`) at which the controller latches `goal_reached` and stops |
| `yaw_tolerance` | `0.25` | Allowed final heading error (`rad`) before stopping |
| `yaw_kp` | `1.2` | Proportional gain for in-place yaw alignment |
| `min_turn_w` | `0.15` | Minimum angular speed (`rad/s`) to overcome static friction |
| `ckpt_path` | `<share>/models/cfc_autoncp_best.pt` | Path to the CfC checkpoint loaded at startup |
| `control_hz` | `20.0` | Control loop and model inference frequency (`Hz`) |
| `max_v` | `0.8` | Maximum linear velocity cap (`m/s`; adjust for Waffle) |
| `max_w` | `1.0` | Maximum angular velocity cap (`rad/s`) |
| `lidar_max_range` | `5.0` | LiDAR range clamp and 18-sector normalization scale (`m`) |
| `stop_dist` | `0.22` | Front-obstacle threshold (`m`) triggering `AVOID_TURN` (floored at `0.22 m`) |
| `sensor_timeout` | `0.5` | Maximum allowed age (`s`) for `/scan` and `/odom` before stopping and resetting `hx` |
| `cmd_frame_id` | `base_link` | Frame ID published in `TwistStamped` commands on `/cmd_vel` |
| `fallback_goal_from_plan` | `true` | Use `/plan` final pose as `goal_xy` when `has_explicit_goal_pose` is `false` |
| `num_sectors` | `18` | Number of angular sectors used when splitting `/scan` ranges |
| `goal_max_dist` | `5.0` | Normalization scale passed to `utils.compute_goal_xy_raw_norm` (`m`) |
| `lookahead_max_dist` | `1.0` | Lookahead coordinate normalization range (`m`) |

> Note: `slowdown_dist` is computed inside `_control_loop` via `max(getattr(self, "slowdown_dist", 0.45), stop_dist + 0.15)` rather than declared as a ROS parameter. In `NEAR_GOAL`, linear velocity is floored at `0.07 m/s` inside `[goal_tolerance, max(goal_tolerance + 0.20, 0.45)]` when `front_min_m > stop_dist + 0.12`.

These are starting values, not safety guarantees. Test in simulation before using a physical robot.

### Topics

* **Subscriptions**
  * `/scan` (`sensor_msgs/msg/LaserScan`)
  * `/odom` (`nav_msgs/msg/Odometry`)
  * `/goal_pose` (`geometry_msgs/msg/PoseStamped`) — sets `has_explicit_goal_pose = True` and resets `goal_reached` / `goal_dist_hist`
  * `/amcl_pose` (`geometry_msgs/msg/PoseWithCovarianceStamped`)
  * `/plan` (`nav_msgs/msg/Path`) — updates `latest_plan`; updates `goal_xy` only when `fallback_goal_from_plan` is enabled and `has_explicit_goal_pose` is `false`
* **Publications**
  * `/cmd_vel` (`geometry_msgs/msg/TwistStamped`)
  * `/lnn/lidar_sector_points` (`sensor_msgs/msg/PointCloud2`) - testing only

### Run the collector

```bash
ros2 run robot_lnn lnn_controller --ros-args \
  -p use_sim_time:=true \
  -p max_v:=0.6 \
  -p max_w:=0.8 \
  -p stop_dist:=0.45 \
  -p goal_tolerance:=0.25
```