"""
ROS 2 Nav2/LNN training-data collector.

1. Build and source the turtlebot3_ws workspace.

2. Start the TurtleBot3 simulation and Nav2, with:
   - /odom — local robot odometry and velocity
   - /scan — 2D LiDAR obstacle measurements
   - /amcl_pose — estimated robot pose in the map frame
   - /goal_pose — navigation goal in the map frame
   - /plan — Nav2 global path in the map frame
   - /cmd_vel — target/teacher velocity commands produced by Nav2
   
3. Run the collector:
   - ros2 run robot_lnn data_collector
   - Optional CSV export (disabled by default):
     ros2 run robot_lnn data_collector --ros-args -p save_csv:=true
     
4. Send one or more Nav2 goals in RViz and let the collector record the episode
   (LiDAR sectors, odometry velocity, robot pose, goal pose, path lookahead points, 
   and Nav2 /cmd_vel targets).
   
5. Press Ctrl+C in the collector terminal to stop and save the episode as
   [TARGET FOLDER]/ep_001.npz, ep_002.npz, and so on.
   When `save_csv` is enabled, a matching ep_001.csv is also written (pose_x,
   pose_y, pose_yaw, goal/sensor summaries, velocity commands, and f0..f31).
   Separate .robot_pose.csv files are no longer generated.
   
Coordinate Framing: Map-frame /goal_pose and /plan points are transformed into 
the robot's local frame before feature extraction and saving.

Input Feature Vector X (32 features):
    X[0] — dt (time delta since previous sample, in seconds)
    X[1] — odom_v (measured linear velocity)
    X[2] — odom_w (measured angular velocity)
    X[3:21] — 18 angular LiDAR sectors (polar bins) summarizing 2D scan points
    X[21] — goal_dist (distance to goal in robot frame)
    X[22] — goal_heading (heading angle to goal in robot frame)
    X[23:26] — 0.3m path point: [x, y, heading] in robot frame
    X[26:29] — 0.6m path point: [x, y, heading] in robot frame
    X[29:32] — 1.0m path point: [x, y, heading] in robot frame
    
Target Vector y (2 features):
    y[0] — teacher linear velocity command (cmd_v)
    y[1] — teacher angular velocity command (cmd_w)

Saved Diagnostics in .npz:
    pose_x, pose_y, pose_yaw — robot pose from /amcl_pose (not used for training)
    timestamp — sampling timestamp in seconds
"""

import math
import re
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from scripts import utils
import csv

from rclpy.executors import MultiThreadedExecutor
from .get_current_robot_pose import MapPoseQuatReader

class ObstacleDataCollector(Node):
    """Collect 32-dim navigation features (X) and velocity targets (y) from Nav2."""

    def __init__(
        self,
        lidar_num_sectors: int = 18,
        max_range: float = 5.0,
        goal_max_dist: float = 5.0,
        lookahead_max_dist: float = 1.0,
        sample_period: float = 0.05,
        save_path: str = "ep_001.npz",
    ):
        super().__init__("obstacle_data_collector")

        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("use_stamped_cmd_vel", True)
        self.declare_parameter("fallback_goal_from_plan", True)
        self.declare_parameter("log_every_n_steps", 100)
        self.declare_parameter("save_csv", False)
        
        cmd_vel_topic = str(self.get_parameter("cmd_vel_topic").value)
        use_stamped_cmd_vel = bool(self.get_parameter("use_stamped_cmd_vel").value)
        self.fallback_goal_from_plan = bool(
            self.get_parameter("fallback_goal_from_plan").value
        )
        self.log_every_n_steps = max(1, int(self.get_parameter("log_every_n_steps").value))
        self.save_csv = bool(self.get_parameter("save_csv").value)
        
        self.lidar_num_sectors = lidar_num_sectors      # number of lidar sector
        self.max_range = max_range                      # lidar max range
        self.goal_max_dist = goal_max_dist
        self.lookahead_max_dist = lookahead_max_dist
        self.sample_period = sample_period
        self.save_path = save_path

        # Sensor and motion states
        self.latest_sectors: np.ndarray | None = np.ones(lidar_num_sectors, dtype=np.float32)   # initialize 18 normalized LiDAR sectors
        self.curr_v = 0.0
        self.curr_w = 0.0
        self.cmd_v = 0.0
        self.cmd_w = 0.0

        # Goal and pose states
        self.goal_xy: tuple[float, float, float] | None = None
        self.has_explicit_goal_pose = False
        self.robot_pose: tuple[float, float, float] | None = None
        self.latest_plan: NavPath | None = None
        self.last_t: float | None = None

        self.samples_X: list[np.ndarray] = []
        self.samples_y: list[np.ndarray] = []
        
        # Diagnostic data (not used for model training)
        self.samples_pose_x = []
        self.samples_pose_y = []
        self.samples_pose_yaw = []
        self.samples_timestamp = []

        # Initialize CSV output and header.
        self.out_npz = Path(self.save_path)
        self.out_npz.parent.mkdir(parents=True, exist_ok=True)
        
        self.csv_path = self.out_npz.with_suffix(".csv")
        self._csv_file = None
        self._csv_writer = None
        
        if self.save_csv:
            self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            
            feature_headers = [f"f{i}" for i in range(32)]
            self._csv_writer.writerow([
                "stamp_sec",
                "dt",
                "pose_x",
                "pose_y",
                "pose_yaw",
                "goal_dist_m",
                "front_min_m",
                "curr_v",
                "curr_w",
                "cmd_v",
                "cmd_w",
                *feature_headers,
            ])

        # Subscriptions
        self.create_subscription(LaserScan, "/scan", self.scan_cb, 10)
        self.create_subscription(Odometry, "/odom", self.odom_cb, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self.goal_cb, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, "/amcl_pose", self.amcl_cb, 10
        )
        self.create_subscription(NavPath, "/plan", self.plan_cb, 10)

        if use_stamped_cmd_vel:
            self.create_subscription(TwistStamped, cmd_vel_topic, self.cmd_stamped_cb, 10)
        else:
            self.create_subscription(Twist, cmd_vel_topic, self.cmd_twist_cb, 10)

        self.create_timer(self.sample_period, self.step_cb)

    def scan_cb(self, msg: LaserScan):
        """Convert 2D LaserScan ranges into normalized minimum-distance sector bins."""
        ranges = np.asarray(msg.ranges, dtype=np.float32)
        if ranges.size == 0:
            return
        # Replace non-finite or sub-minimum range readings with max_range.
        invalid = ~np.isfinite(ranges) | (ranges <= msg.range_min)
        ranges[invalid] = self.max_range
        ranges = np.clip(ranges, 0.0, self.max_range) / self.max_range

        # Split scan points into angular sectors and take the closest return per sector.
        chunks = np.array_split(ranges, self.lidar_num_sectors)
        self.latest_sectors = np.asarray([c.min() for c in chunks], dtype=np.float32)

    def odom_cb(self, msg: Odometry):
        """Store measured linear and angular velocities from /odom."""
        v = float(msg.twist.twist.linear.x)
        w = float(msg.twist.twist.angular.z)
        if math.isfinite(v) and math.isfinite(w):
            self.curr_v = v
            self.curr_w = w

    # Both callbacks normalize different ROS Twist message schemas (TwistStamped vs. Twist)
    # into the single latest target velocity pair (self.cmd_v, self.cmd_w) used by step_cb.
    def cmd_stamped_cb(self, msg: TwistStamped):
        """Store target velocity command from a stamped Twist message."""
        v = float(msg.twist.linear.x)
        w = float(msg.twist.angular.z)
        if math.isfinite(v) and math.isfinite(w):
            self.cmd_v = v
            self.cmd_w = w

    def cmd_twist_cb(self, msg: Twist):
        """Store target velocity command from an unstamped Twist message."""
        v = float(msg.linear.x)
        w = float(msg.angular.z)
        if math.isfinite(v) and math.isfinite(w):
            self.cmd_v = v
            self.cmd_w = w

    def goal_cb(self, msg: PoseStamped):
        """Update map-frame goal pose from an explicit /goal_pose message."""
        # this callback subscribe 2D Goal Pose
        p = msg.pose.position
        q = msg.pose.orientation
        gx, gy = float(p.x), float(p.y)
        gyaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
        if math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw):
            self.goal_xy = (gx, gy, gyaw)
            # if subscribed, it will not use fallback in plan_cb
            self.has_explicit_goal_pose = True

    def amcl_cb(self, msg: PoseWithCovarianceStamped):
        """Update estimated map-frame robot pose (x, y, yaw) from /amcl_pose."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        rx, ry = float(p.x), float(p.y)
        ryaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
        if math.isfinite(rx) and math.isfinite(ry) and math.isfinite(ryaw):
            self.robot_pose = (rx, ry, ryaw)

    def plan_cb(self, msg: NavPath):
        """Cache latest Nav2 path and optionally infer goal from the final pose."""
        if len(msg.poses) < 2:
            return
        self.latest_plan = msg

        # Fallback for NavigateToPose / NavigateThroughPoses / waypoint_follower
        # when /goal_pose was not published.
        if self.fallback_goal_from_plan and not self.has_explicit_goal_pose:
            last_pose = msg.poses[-1].pose
            gx = float(last_pose.position.x)
            gy = float(last_pose.position.y)
            q = last_pose.orientation
            gyaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
            if math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw):
                self.goal_xy = (gx, gy, gyaw)

    def step_cb(self):
        """Build one 32-dim feature sample and target pair at each timer tick."""
        if (
            self.latest_sectors is None
            or self.robot_pose is None
            or self.goal_xy is None
            or self.latest_plan is None
        ):
            return

        now = self.get_clock().now()
        now_mono = time.monotonic()
        
        # Compute clamped elapsed time since the previous sample.
        # dt is the time elapsed since the previous recorded sample.
        # With sample_period = 0.05, the actual dt may be slightly different, 
        # for example 0.051 or 0.049, because of timer scheduling.
        dt = (
            self.sample_period
            if self.last_t is None
            else max(1e-3, min(0.5, now_mono - self.last_t))
        )
        self.last_t = now_mono

        # Compute normalized goal distance and heading in the robot frame.
        goal_dist_norm, goal_heading_norm = utils.compute_goal_xy_raw_norm(
            self.robot_pose,
            self.goal_xy,
            goal_max_dist=self.goal_max_dist,
        )

        # Extract 0.3m, 0.6m, and 1.0m lookahead points (3 values each -> 9 total).
        lookahead = utils.compute_path_lookahead(
            self.latest_plan,
            self.robot_pose,
            distances=(0.3, 0.6, 1.0),
            lookahead_max_dist=self.lookahead_max_dist,
        )
        lookahead_arr = np.asarray(lookahead, dtype=np.float32).reshape(-1)
        if lookahead_arr.shape[0] != 9:
            self.get_logger().warn(
                f"Unexpected lookahead shape {lookahead_arr.shape}, expected (9,); skipping sample."
            )
            return

        goal_feat = np.array([goal_dist_norm, goal_heading_norm], dtype=np.float32)
        la_03 = lookahead_arr[0:3]
        la_06 = lookahead_arr[3:6]
        la_10 = lookahead_arr[6:9]
        
        # 32-element input feature vector X
        feat = np.concatenate(
            [
                np.array([dt, self.curr_v, self.curr_w], dtype=np.float32),
                self.latest_sectors,
                goal_feat,
                lookahead_arr,
            ],
            axis=0,
        )
        
        # 2-element velocity command target y
        target = np.array([self.cmd_v, self.cmd_w], dtype=np.float32)

        if feat.shape[0] != 32 or not (np.isfinite(feat).all() and np.isfinite(target).all()):
            self.get_logger().warn("Invalid or non-finite feature/target detected; skipping sample.")
            return
        
        # compute human-readable metrics for CSV logging
        rx, ry, ryaw = self.robot_pose
        gx, gy, _ = self.goal_xy
        goal_dist_m = math.hypot(gx - rx, gy - ry)

        # Convert normalized sector distances (0..1) back to meters using max_range.
        front_min_m = float(np.min(self.latest_sectors) * self.max_range)
        feat_values = [f"{float(v):.6f}" for v in feat]
        
        stamp_sec = now.nanoseconds * 1e-9
        
        if self._csv_writer is not None:
            # Record in csv for visual data.
            self._csv_writer.writerow([
                f"{stamp_sec:.6f}",
                f"{dt:.6f}",
                f"{rx:.6f}",
                f"{ry:.6f}",
                f"{ryaw:.6f}",
                f"{goal_dist_m:.4f}",
                f"{front_min_m:.4f}",
                f"{self.curr_v:.4f}",
                f"{self.curr_w:.4f}",
                f"{self.cmd_v:.4f}",
                f"{self.cmd_w:.4f}",
                *feat_values,
            ])

        # Append sample to in-memory episode buffers.
        self.samples_X.append(feat)
        self.samples_y.append(target)

        # Record robot pose for diagnostics only (not used for training).
        self.samples_pose_x.append(rx)
        self.samples_pose_y.append(ry)
        self.samples_pose_yaw.append(ryaw)

        # Timestamp of this sampling tick (seconds).
        self.samples_timestamp.append(stamp_sec)

        count = len(self.samples_X)
        
        # Flush CSV periodically (~1s at 20 Hz) to reduce data loss on abrupt exit.
        if self._csv_file is not None and count % 20 == 0:
            self._csv_file.flush()

        # Log detailed state and progress periodically.
        if count % self.log_every_n_steps == 0:
            self.get_logger().info(
                f"\n[Goal & Lookahead]\n"
                f"  goal (dist, heading) : [{goal_feat[0]:+.3f}, {goal_feat[1]:+.3f}]\n"
                f"  0.3m (x, y, heading) : [{la_03[0]:+.3f}, {la_03[1]:+.3f}, {la_03[2]:+.3f}]\n"
                f"  0.6m (x, y, heading) : [{la_06[0]:+.3f}, {la_06[1]:+.3f}, {la_06[2]:+.3f}]\n"
                f"  1.0m (x, y, heading) : [{la_10[0]:+.3f}, {la_10[1]:+.3f}, {la_10[2]:+.3f}]\n"
                f"  cmd  (v, w)          : [{self.cmd_v:+.3f}, {self.cmd_w:+.3f}]\n"
                f"Recorded {count} steps | v={self.cmd_v:.2f}, w={self.cmd_w:.2f}, goal_dist_norm={goal_dist_norm:.2f}"
            )
            
    def close_csv(self):
        """Flush and close the CSV output file if it is still open."""
        if hasattr(self, "_csv_file") and self._csv_file and not self._csv_file.closed:
            self._csv_file.flush()
            self._csv_file.close()
            
    def _remove_csv_if_exists(self):
        """Delete the CSV file if it exists on disk."""
        try:
            csv_file = Path(self.csv_path)
            if csv_file.exists():
                csv_file.unlink()
        except OSError as exc:
            self.get_logger().warn(f"Failed to remove unused CSV {self.csv_path}: {exc}")
            
    def save(self):
        """Save .npz only when samples exist; remove any leftover CSV otherwise."""
        self.close_csv()
        
        if len(self.samples_X) == 0:
            self._remove_csv_if_exists()
            self.get_logger().warn("No samples recorded; nothing saved.")
            return
        
        X = np.stack(self.samples_X, axis=0)
        y = np.stack(self.samples_y, axis=0)
        
        # convert robot pose x, y, pose_yaw, but not for training
        pose_x = np.asarray(self.samples_pose_x, dtype=np.float32)
        pose_y = np.asarray(self.samples_pose_y, dtype=np.float32)
        pose_yaw = np.asarray(self.samples_pose_yaw, dtype=np.float32)
        timestamp = np.asarray(self.samples_timestamp, dtype=np.float64)

        assert len(X) == len(y)
        assert len(X) == len(pose_x)
        assert len(X) == len(pose_y)
        assert len(X) == len(pose_yaw)
        assert len(X) == len(timestamp)

        Path(self.save_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.save_path, 
            X=X, 
            y=y,
            pose_x=pose_x,
            pose_y=pose_y,
            pose_yaw=pose_yaw,
            timestamp=timestamp,
        )
        
        if self.save_csv:
            self.get_logger().info(f"Saved {len(X)} steps to {self.out_npz} and {self.csv_path}")
        else:
            self.get_logger().info(f"Saved {len(X)} steps to {self.out_npz} (CSV disabled)")
        
def get_next_episode_index(record_dir: Path, prefix: str = "ep_") -> int:
    """Return the next sequential episode index based on existing .npz files."""
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.npz$")
    max_idx = 0

    for file_path in record_dir.glob(f"{prefix}*.npz"):
        match = pattern.match(file_path.name)
        if match:
            max_idx = max(max_idx, int(match.group(1)))

    return max_idx + 1

def build_next_episode_path(
    record_dir: Path, prefix: str = "ep_", width: int = 3
) -> tuple[int, Path]:
    """Build the index and zero-padded file path for the next episode."""
    next_idx = get_next_episode_index(record_dir=record_dir, prefix=prefix)
    next_path = record_dir / f"{prefix}{next_idx:0{width}d}.npz"
    return next_idx, next_path

def inspect_ep001_format(record_dir: Path, logger=None) -> dict | None:
    """Inspect array shapes and dtypes of ep_001.npz if it already exists."""
    ep001_path = record_dir / "ep_001.npz"
    if not ep001_path.exists():
        return None

    with np.load(ep001_path) as data:
        summary = {
            key: {"shape": data[key].shape, "dtype": str(data[key].dtype)}
            for key in data.files
        }

    if logger is not None:
        logger.info(f"Checked {ep001_path}: {summary}")
    return summary

def main(args=None):
    """Initialize ROS 2, run ObstacleDataCollector until Ctrl+C, and save data."""
    rclpy.init(args=args)

    record_dir = utils.get_package_folder("robot_lnn", "record_data", create=True)
    next_idx, next_save_path = build_next_episode_path(record_dir)
    
    node = ObstacleDataCollector(save_path=str(next_save_path))

    executor = MultiThreadedExecutor()
    executor.add_node(node)

    inspect_ep001_format(record_dir, logger=node.get_logger())
    node.get_logger().info(f"Next episode index: {next_idx} -> saving to {next_save_path}")

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()