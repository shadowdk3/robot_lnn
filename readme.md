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

path 1

pos=(1.7393, 1.4077) | q=(0.0000, 0.0000, 0.9254, 0.3790)
pos=(1.6293, 2.4091) | q=(0.0000, 0.0000, 0.2695, 0.9630)
pos=(2.1762, 2.3538) | q=(0.0000, 0.0000, -0.3577, 0.9338)
pos=(2.2393, 1.5912) | q=(0.0000, 0.0000, 0.9148, -0.4040)
pos=(1.9964, 0.8918) | q=(0.0000, 0.0000, -0.5574, 0.8303)
pos=(2.6365, 0.6084) | q=(0.0000, 0.0000, 0.1962, 0.9806)
pos=(3.0526, 1.3659) | q=(0.0000, 0.0000, 0.8211, 0.5707)




    # raw_waypoints: list[tuple[float, float, float, float, float, float]] = [
    #     (1.7393, 1.4077, 0.0000, 0.0000,  0.9254,  0.3790),
    #     (1.6293, 2.4091, 0.0000, 0.0000,  0.2695,  0.9630),
    #     (2.1762, 2.3538, 0.0000, 0.0000, -0.3577,  0.9338),
    #     (2.2393, 1.5912, 0.0000, 0.0000,  0.9148, -0.4040),
    #     (1.9964, 0.8918, 0.0000, 0.0000, -0.5574,  0.8303),
    #     (2.6365, 0.6084, 0.0000, 0.0000,  0.1962,  0.9806),
    #     (3.0526, 1.3659, 0.0000, 0.0000,  0.8211,  0.5707),
    # ]
    