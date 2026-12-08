# robot_lnn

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
