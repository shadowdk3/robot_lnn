"""
ROS 2 Nav2/LNN training-data collector.

1. Build and source the turtlebot3_ws workspace.
2. Start the TurtleBot3 simulation and Nav2, with:
   - /odom for robot velocity
   - /scan for obstacle measurements
   - /amcl_pose for the robot pose estimated in the map
   - /goal_pose for the destination selected in RViz
   - /plan for Nav2's global path
   - /cmd_vel for Nav2's recorded velocity commands
3. Run the collector:
   - ros2 run robot_lnn data_collector
4. Send one or more Nav2 goals and let the collector record the navigation
   episode. It should capture the scan sectors, odometry velocity, robot pose,
   goal pose, and the corresponding Nav2 command at each sample.
5. Press Ctrl+C in the collector terminal to stop and save the episode as
   record_data/ep_001.npz, ep_002.npz, and so on.

Topic frames:
   - /odom is used for local robot motion and velocity.
   - /scan is used for local obstacle measurements.
   - /amcl_pose gives the estimated robot pose in the map frame.
   - /goal_pose gives the navigation goal in the map frame.
   - /plan gives the Nav2 path in the map frame.
   - /cmd_vel is the target/teacher velocity produced by Nav2.

For training, convert map-frame goal and path values into robot-relative
features before saving them with the LiDAR and odometry features.

The saved input has 32 columns:
  [dt, odom_v, odom_w, 18 LiDAR sectors, goal_dist, goal_heading,
   point_0.3m(x,y,heading), point_0.6m(x,y,heading),
   point_1.0m(x,y,heading)]


X[0]      dt
X[1]      odom_v
X[2]      odom_w
X[3:21]   18 個 LiDAR sector
X[21]     goal distance
X[22]     goal heading

X[23:26]  0.3m point: [x, y, heading]
X[26:29]  0.6m point: [x, y, heading]
X[29:32]  1.0m point: [x, y, heading]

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

class ObstacleDataCollector(Node):
    """Collect 32-dim navigation features (X) and velocity targets (y) from Nav2."""

    def __init__(
        self,
        num_sectors: int = 18,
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

        cmd_vel_topic = str(self.get_parameter("cmd_vel_topic").value)
        use_stamped_cmd_vel = bool(self.get_parameter("use_stamped_cmd_vel").value)
        self.fallback_goal_from_plan = bool(
            self.get_parameter("fallback_goal_from_plan").value
        )
        self.log_every_n_steps = max(1, int(self.get_parameter("log_every_n_steps").value))

        self.num_sectors = num_sectors
        self.max_range = max_range
        self.goal_max_dist = goal_max_dist
        self.lookahead_max_dist = lookahead_max_dist
        self.sample_period = sample_period
        self.save_path = save_path

        # Sensor and motion states
        self.latest_sectors: np.ndarray | None = np.ones(num_sectors, dtype=np.float32)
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
        
        # 初始化 CSV 檔案與標題列（20 Hz 即時寫入全部 32 維特徵）
        out_npz = Path(self.save_path)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path = out_npz.with_suffix(".csv")
        self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        
        feature_headers = [f"f{i}" for i in range(32)]
        self._csv_writer.writerow([
            "stamp_sec",
            "dt",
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
        ranges = np.asarray(msg.ranges, dtype=np.float32)
        if ranges.size == 0:
            return
        invalid = ~np.isfinite(ranges) | (ranges <= msg.range_min)
        ranges[invalid] = self.max_range
        ranges = np.clip(ranges, 0.0, self.max_range) / self.max_range

        chunks = np.array_split(ranges, self.num_sectors)
        self.latest_sectors = np.asarray([c.min() for c in chunks], dtype=np.float32)

    def odom_cb(self, msg: Odometry):
        v = float(msg.twist.twist.linear.x)
        w = float(msg.twist.twist.angular.z)
        if math.isfinite(v) and math.isfinite(w):
            self.curr_v = v
            self.curr_w = w

    def cmd_stamped_cb(self, msg: TwistStamped):
        v = float(msg.twist.linear.x)
        w = float(msg.twist.angular.z)
        if math.isfinite(v) and math.isfinite(w):
            self.cmd_v = v
            self.cmd_w = w

    def cmd_twist_cb(self, msg: Twist):
        v = float(msg.linear.x)
        w = float(msg.angular.z)
        if math.isfinite(v) and math.isfinite(w):
            self.cmd_v = v
            self.cmd_w = w

    def goal_cb(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation
        gx, gy = float(p.x), float(p.y)
        gyaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
        if math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw):
            self.goal_xy = (gx, gy, gyaw)
            self.has_explicit_goal_pose = True

    def amcl_cb(self, msg: PoseWithCovarianceStamped):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        rx, ry = float(p.x), float(p.y)
        ryaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
        if math.isfinite(rx) and math.isfinite(ry) and math.isfinite(ryaw):
            self.robot_pose = (rx, ry, ryaw)

    def plan_cb(self, msg: NavPath):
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
        if (
            self.latest_sectors is None
            or self.robot_pose is None
            or self.goal_xy is None
            or self.latest_plan is None
        ):
            return

        now = self.get_clock().now()
        now_mono = time.monotonic()
        
        dt = (
            self.sample_period
            if self.last_t is None
            else max(1e-3, min(0.5, now_mono - self.last_t))
        )
        self.last_t = now_mono

        goal_dist_norm, goal_heading_norm = utils.compute_goal_xy_raw_norm(
            self.robot_pose,
            self.goal_xy,
            goal_max_dist=self.goal_max_dist,
        )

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
        
        feat = np.concatenate(
            [
                np.array([dt, self.curr_v, self.curr_w], dtype=np.float32),
                self.latest_sectors,
                goal_feat,
                lookahead_arr,
            ],
            axis=0,
        )
        target = np.array([self.cmd_v, self.cmd_w], dtype=np.float32)

        if feat.shape[0] != 32 or not (np.isfinite(feat).all() and np.isfinite(target).all()):
            self.get_logger().warn("Invalid or non-finite feature/target detected; skipping sample.")
            return
        
        rx, ry, _ = self.robot_pose
        gx, gy, _ = self.goal_xy
        goal_dist_m = math.hypot(gx - rx, gy - ry)
        # f3:21 是歸一化後的扇區距離（0..1），乘上 max_range 還原為公尺
        front_min_m = float(np.min(self.latest_sectors) * self.max_range)
        feat_values = [f"{float(v):.6f}" for v in feat]
        
        stamp_sec = now.nanoseconds * 1e-9
        self._csv_writer.writerow([
            f"{stamp_sec:.6f}",
            f"{dt:.6f}",
            f"{goal_dist_m:.4f}",
            f"{front_min_m:.4f}",
            f"{self.curr_v:.4f}",
            f"{self.curr_w:.4f}",
            f"{self.cmd_v:.4f}",
            f"{self.cmd_w:.4f}",
            *feat_values,
        ])

        # Separate debug log for goal [dist_norm, heading_norm] and lookahead [x, y, heading]
        # self.get_logger().info(
        #     f"\n[Goal & Lookahead]\n"
        #     f"  goal (dist, heading) : [{goal_feat[0]:+.3f}, {goal_feat[1]:+.3f}]\n"
        #     f"  0.3m (x, y, heading) : [{la_03[0]:+.3f}, {la_03[1]:+.3f}, {la_03[2]:+.3f}]\n"
        #     f"  0.6m (x, y, heading) : [{la_06[0]:+.3f}, {la_06[1]:+.3f}, {la_06[2]:+.3f}]\n"
        #     f"  1.0m (x, y, heading) : [{la_10[0]:+.3f}, {la_10[1]:+.3f}, {la_10[2]:+.3f}]\n"
        #     f"  cmd  (v, w)          : [{self.cmd_v:+.3f}, {self.cmd_w:+.3f}]"
        # )

        self.samples_X.append(feat)
        self.samples_y.append(target)

        # count = len(self.samples_X)
        # if count % self.log_every_n_steps == 0:
        #     self.get_logger().info(
        #         f"Recorded {count} steps | v={self.cmd_v:.2f}, w={self.cmd_w:.2f}, goal_dist_norm={goal_dist_norm:.2f}"
        #     )

        count = len(self.samples_X)
        if count % 20 == 0:  # ~1s at 20 Hz，避免緩衝區累積太久
            self._csv_file.flush()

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
        if hasattr(self, "_csv_file") and self._csv_file and not self._csv_file.closed:
            self._csv_file.flush()
            self._csv_file.close()
            
    def save(self):
        self.close_csv()
        if len(self.samples_X) == 0:
            self.get_logger().warn("No samples recorded; nothing saved.")
            return
        X = np.stack(self.samples_X, axis=0)
        y = np.stack(self.samples_y, axis=0)
        Path(self.save_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.save_path, X=X, y=y)
        out_npz = Path(self.save_path)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        # self.get_logger().info(f"Saved {len(X)} steps to {self.save_path}")
        self.get_logger().info(f"Saved {len(X)} steps to {out_npz} and {self.csv_path}")

def get_next_episode_index(record_dir: Path, prefix: str = "ep_") -> int:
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
    next_idx = get_next_episode_index(record_dir=record_dir, prefix=prefix)
    next_path = record_dir / f"{prefix}{next_idx:0{width}d}.npz"
    return next_idx, next_path


def inspect_ep001_format(record_dir: Path, logger=None) -> dict | None:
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
    rclpy.init(args=args)

    record_dir = utils.get_package_folder("robot_lnn", "record_data", create=True)
    next_idx, next_save_path = build_next_episode_path(record_dir)

    node = ObstacleDataCollector(save_path=str(next_save_path))

    inspect_ep001_format(record_dir, logger=node.get_logger())
    node.get_logger().info(f"Next episode index: {next_idx} -> saving to {next_save_path}")

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()