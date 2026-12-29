import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2
from geometry_msgs.msg import TwistStamped, PoseWithCovarianceStamped, PoseStamped
from nav_msgs.msg import Odometry, Path as NavPath
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from pathlib import Path
from ament_index_python.packages import get_package_share_directory

import torch
import numpy as np
import sys 
import csv
import math

from datetime import datetime
from collections import deque

# train.py serializes TrainConfig while running as the "__main__" module.
# Register the equivalent class name here so older checkpoints can be loaded.
from scripts.train import TrainConfig
setattr(sys.modules["__main__"], "TrainConfig", TrainConfig)

from scripts.model import ObstacleCfCModel, load_model
from scripts import utils

from time import perf_counter
import json
        
SCRIPTS_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPTS_DIR.parent

class LNNController(Node):
    def __init__(self):
        super().__init__("LNN_controller")
        
        default_log = (
            PKG_DIR / "models" / "logs"
        )
        
        default_log.mkdir(parents=True, exist_ok=True)

        # Unique timestamped event log 
        self._event_log_path = default_log / f"goal_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        self._event_log_file = open(self._event_log_path, mode="a", encoding="utf-8")
        self.get_logger().info(f"Logging goal events to: {self._event_log_path}")
        
        # CSV log
        csv_path = default_log / f"control_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        self._csv_file = open(csv_path, mode="w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        feature_headers = [f"f{i}" for i in range(32)]
        self._csv_writer.writerow([
            "stamp_sec",
            "predict_time_ms",
            "dt",
            "robot_x",
            "robot_y",
            "robot_yaw",
            "goal_x",
            "goal_y",
            "goal_yaw",
            "lidar_angle_min",
            "lidar_angle_max",
            "lidar_angle_increment",
            "lidar_range_min",
            "lidar_range_max",
            "lidar_range_count",
            "lidar_ranges_json",
            "goal_dist_m",
            "front_min_m",
            "curr_v",
            "curr_w",
            "raw_v",
            "raw_w",
            "cmd_mode",
            "cmd_v",
            "cmd_w",
            *feature_headers,
        ])
        
        self._log_goal_event(
            text = f"Logging control data to: {csv_path}"
        )

        # checkpoint path
        default_ckpt = str(
            Path(get_package_share_directory("robot_lnn"))
            / "models"
            / "cfc_autoncp_best.pt"
        )
                
        self.declare_parameter("goal_tolerance", 0.25)              # Declares goal-stop radius (m) so it can be overridden via --ros-args.
        self.declare_parameter("yaw_tolerance", 0.25)               # Declares allowed final heading error (rad) before stopping.
        self.declare_parameter("yaw_kp", 1.2)                       # Proportional gain for in-place yaw alignment.
        self.declare_parameter("min_turn_w", 0.15)                  # Minimum angular speed (rad/s) to overcome static friction.
        self.declare_parameter("ckpt_path", default_ckpt)           # Declares checkpoint path parameter.
        self.declare_parameter("control_hz", 20.0)                  # Declares control loop frequency (Hz).
        self.declare_parameter("max_v", 0.8)                        # TurtleBot3 Burger safe cap (adjust to 0.26 for Waffle)  # Declares linear speed clamp.
        self.declare_parameter("max_w", 1.0)                        # Declares angular speed clamp (rad/s).
        self.declare_parameter("lidar_max_range", 5.0)              # Declares LiDAR clamp and normalization ceiling (m).
        self.declare_parameter("stop_dist", 0.22)                   # Emergency front stop threshold (m)  # Declares obstacle stop threshold.
        self.declare_parameter("sensor_timeout", 0.5)               # Declares max staleness (s) before treating sensors as dead.
        self.declare_parameter("cmd_frame_id", "base_link")         # Declares frame_id stamped on /cmd_vel.
        self.declare_parameter("fallback_goal_from_plan", True)     # Allows deriving goal_xy from /plan when no explicit /goal_pose is active.
        self.declare_parameter("num_sectors", 18)                   # Declares angular sector count for LiDAR reduction.
        self.declare_parameter("goal_max_dist", 5.0)                # Declares goal distance normalization scale (m).
        self.declare_parameter("lookahead_max_dist", 1.0)           # Declares path lookahead normalization scale (m).

        ckpt_path = Path(self.get_parameter("ckpt_path").value)                                     # Reads checkpoint path parameter.
        self.control_hz = float(self.get_parameter("control_hz").value)                             # Reads control frequency as float.
        self.max_v = float(self.get_parameter("max_v").value)                                       # Reads linear velocity cap.
        self.max_w = float(self.get_parameter("max_w").value)                                       # Reads angular velocity cap.
        self.lidar_max_range = float(self.get_parameter("lidar_max_range").value)                   # Reads LiDAR normalization range.
        self.stop_dist = float(self.get_parameter("stop_dist").value)                               # Reads emergency stop distance.
        self.sensor_timeout = float(self.get_parameter("sensor_timeout").value)                     # Reads sensor timeout threshold.
        self.cmd_frame_id = str(self.get_parameter("cmd_frame_id").value)                           # Reads command frame ID.
        self.fallback_goal_from_plan = bool(self.get_parameter("fallback_goal_from_plan").value)    # Reads fallback flag.
        self.num_sectors = int(self.get_parameter("num_sectors").value)                             # Reads sector count.
        self.goal_max_dist = float(self.get_parameter("goal_max_dist").value)                       # Reads goal normalization scale.
        self.lookahead_max_dist = float(self.get_parameter("lookahead_max_dist").value)             # Reads lookahead normalization scale.
        self.yaw_tolerance = float(self.get_parameter("yaw_tolerance").value)                       # Reads yaw tolerance parameter.
        self.yaw_kp = float(self.get_parameter("yaw_kp").value)                                     # Reads yaw proportional gain parameter.
        self.min_turn_w = float(self.get_parameter("min_turn_w").value)                             # Reads minimum turning speed parameter.
        self.goal_tolerance = float(self.get_parameter("goal_tolerance").value)                     # Reads goal tolerance.
        self.goal_reached = False                                                                   # Latch preventing re-driving after reaching a goal until a new goal arrives.
        self.aligning_yaw = False                                                                   # Latch indicating distance is met and robot is pivoting in place.
        self.goal_dist_hist: deque[float] = deque(maxlen=5)                                         # ~0.25 s window at 20 Hz; smooths goal distance against AMCL jitter.
        self.low_v_steps: int = 0                                                                   # Counts consecutive ticks where raw_v <= 0.02 (model stalls or refuses forward motion).

        # Obstacle avoidance state.
        self.avoid_state = "NORMAL"
        self.avoid_direction = 0.0
        self.avoid_start_time = None
        
        self._csv_rows_since_flush = 0

        self.prev_cmd_w: float = 0.0
        self.align_stall_ticks: int = 0
        self.last_align_yaw: float | None = None

        def _cfg_get(cfg, key, default):
            if isinstance(cfg, dict):
                return cfg.get(key, default)
            return getattr(cfg, key, default)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.ckpt_cfg = load_model(ckpt_path, self.device)
        self.in_features = int(_cfg_get(self.ckpt_cfg, "in_features", 32))          # 32-feature
        self.out_features = int(_cfg_get(self.ckpt_cfg, "out_features", 2))

        if self.in_features != 32 or self.out_features != 2:
            raise ValueError(
                f"Checkpoint dimension mismatch: "
                f"in_features={self.in_features}, "
                f"out_features={self.out_features}; expected 32 and 2."
            )
    
        self.hx: torch.Tensor | None = None                         # Recurrent hidden state of the CfC network; None resets memory.
        self.latest_scan: LaserScan | None = None                   # Most recent /scan message.
        self.latest_odom: Odometry | None = None                    # Most recent /odom message.
        self.goal_xy: tuple[float, float, float] | None = None      # Active target (x, y, yaw).
        self.has_explicit_goal_pose: bool = False                   # True while an explicit /goal_pose overrides /plan fallback.
        self.robot_pose: tuple[float, float, float] | None = None   # Latest localized pose (x, y, yaw) from AMCL.
        self.latest_plan: NavPath | None = None                     # Most recent Nav2 /plan path.
        self.last_scan_time = None                                  # Timestamp of last /scan callback for staleness checks.
        self.last_odom_time = None                                  # Timestamp of last /odom callback for staleness checks.
        self.last_tick_time = None                                  # Timestamp of previous control step for computing dt.
        self._event_last_logged_sec: dict[str, float] = {}          # Tracks last log time per throttle key to rate-limit events.
        
        self.create_subscription(LaserScan, "/scan", self.scan_cb, 10)
        self.create_subscription(Odometry, "/odom", self.odom_cb, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self.goal_cb, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, "/amcl_pose", self.amcl_cb, 10
        )
        self.create_subscription(NavPath, "/plan", self.plan_cb, 10)
        
        self.cmd_pub = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        
        # lidar point test
        self.sector_points_pub = self.create_publisher(
            PointCloud2,
            "/lnn/lidar_sector_points",
            10
        )
        
        self.timer = self.create_timer(1.0 / self.control_hz, self._control_loop)
        
        self._log_goal_event(
            text = f"Loaded {ckpt_path.name} on {self.device} @ {self.control_hz} Hz"
        )
        
    def _log_goal_event(
        self,
        text: str,
        *,
        level: str = "INFO",
        throttle_duration_sec: float = 0.0,
        throttle_key: str | None = None,
        log_to_console: bool = True,
    ) -> None:
        """Writes throttled, severity-tagged events to console and disk."""
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        level_upper = level.upper()
        key = throttle_key if throttle_key is not None else f"{level_upper}:{text}"

        # Applies rate limiting only when requested.
        if throttle_duration_sec > 0.0:
            last_sec = self._event_last_logged_sec.get(key)
            if last_sec is not None and (now_sec - last_sec) < throttle_duration_sec:
                return
            self._event_last_logged_sec[key] = now_sec

        logger = self.get_logger()
        if log_to_console: # Optionally mirrors event to ROS console output.
            if level_upper == "WARN" or level_upper == "WARNING":
                logger.warn(text)
            elif level_upper == "ERROR":
                logger.error(text)
            else:
                logger.info(text)

        if getattr(self, "_event_log_file", None) is not None and not self._event_log_file.closed:
            self._event_log_file.write(f"[{now_sec:.6f}] [{level_upper}] {text}\n")
            self._event_log_file.flush()  # Flushes immediately so crashes/SIGKILL do not lose recent events.
    
    def scan_cb(self, msg: LaserScan):
        """Handles incoming LiDAR scan messages."""
        self.latest_scan = msg
        self.last_scan_time = self.get_clock().now()
        
    def odom_cb(self, msg: Odometry):
        """Handles incoming odometry messages."""
        self.latest_odom = msg
        self.last_odom_time = self.get_clock().now()
        
    def amcl_cb(self, msg: PoseWithCovarianceStamped) -> None:
        """Handles AMCL localization updates."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        rx, ry = float(p.x), float(p.y)
        ryaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
        # Rejects NaN/Inf poses to protect math/model inputs.
        if math.isfinite(rx) and math.isfinite(ry) and math.isfinite(ryaw):
            self.robot_pose = (rx, ry, ryaw)

    def _set_goal(
        self,
        new_goal: tuple[float, float, float],
        source: str,
    ) -> None:
        """Centralizes goal updates, state resets, and event logging."""
        gx, gy, gyaw = new_goal
        
        is_new_goal = (
            self.goal_xy is None
            or math.hypot(gx - self.goal_xy[0], gy - self.goal_xy[1]) > 0.10
        )   # True only on the first goal or when XY shifts by more than 0.10 m.
        
        # Checks numeric validity before resetting recurrent state.
        if math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw):
            # Resets CfC hidden state on first goal or >5 cm spatial shift.
            # TODO: allow rotate at the same point in the future
            if is_new_goal:
                # Clears recurrent memory so old trajectory dynamics do not bias the new leg.
                self.hx = None
                self.goal_reached = False
                self.aligning_yaw = False
                self.goal_dist_hist.clear()     # Clears old distance samples so smoothing starts fresh.
                self.low_v_steps = 0
        self.goal_xy = new_goal
        
        if is_new_goal:
            self._log_goal_event(
                text = f"[New goal set][{source}]: {self.goal_xy}"
            )  # Logs only real goal changes instead of repeated /plan refreshes.
            
            self.prev_cmd_w = 0.0
            self.align_stall_ticks = 0
            self.last_align_yaw = None

    def plan_cb(self, msg: NavPath) -> None:
        """Handles Nav2 path updates on /plan."""
        if len(msg.poses) < 2:
            return
        self.latest_plan = msg
        
        # Only derives goal from plan when no explicit /goal_pose is active.
        if self.fallback_goal_from_plan and not self.has_explicit_goal_pose:
            last_pose = msg.poses[-1].pose
            gx = float(last_pose.position.x)
            gy = float(last_pose.position.y)
            q = last_pose.orientation
            gyaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
           
            if (
                self.goal_xy is None
                or math.hypot(gx - self.goal_xy[0], gy - self.goal_xy[1]) > 0.10
            ):
                self._set_goal(new_goal=(gx, gy, gyaw), source="plan_cb")
            else:
                # Same goal: refresh only the latest yaw and plan without wiping goal_dist_hist, hx, or aligning_yaw.
                self.goal_xy = (gx, gy, gyaw)

                
    def goal_cb(self, msg: PoseStamped) -> None:
        """Handles explicit goal poses on /goal_pose."""
        p = msg.pose.position
        q = msg.pose.orientation
        gx, gy = float(p.x), float(p.y)
        gyaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
        self._set_goal(
            new_goal = (gx, gy, gyaw), 
            source = "goal_cb",
            )
        self.has_explicit_goal_pose = True
        
        
    def _publish_stop(self) -> None:
        """Publishes zero linear and angular velocity to halt the robot."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.cmd_frame_id
        self.cmd_pub.publish(msg)
        
    # check lidar scan points
    def _publish_sector_points(
        self,
        sector_mins: np.ndarray,
        scan: LaserScan
    ) -> None:

        points = []

        num_sectors = len(sector_mins)
        sector_size = len(scan.ranges) / num_sectors

        for i, distance in enumerate(sector_mins):

            # Calculate the center index of this sector
            center_index = int((i + 0.5) * sector_size)

            # Calculate the corresponding LiDAR angle
            angle = scan.angle_min + center_index * scan.angle_increment

            # Convert polar coordinates to Cartesian coordinates
            x = distance * math.cos(angle)
            y = distance * math.sin(angle)

            if i >= 8:
                points.append((x, y, 0.0))

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = scan.header.frame_id

        cloud = point_cloud2.create_cloud_xyz32(header, points)

        self.sector_points_pub.publish(cloud)
    
    def _extract_18_sectors(self, scan: LaserScan) -> tuple[np.ndarray, float]:
        
        """Convert 360-deg LaserScan into 18 normalized sectors matching your training pipeline."""
        # Converts scan ranges to float32 NumPy array.
        ranges = np.asarray(scan.ranges, dtype=np.float32)
        # Replaces non-finite readings so min/clip stay well-defined.
        ranges = np.nan_to_num(
            ranges,
            nan=self.lidar_max_range,
            posinf=self.lidar_max_range,
            neginf=0.0,
        )
        # Bounds readings to sensor min and configured max.
        ranges = np.clip(ranges, scan.range_min, self.lidar_max_range)

        # Split into 18 equal angular bins (20 deg each) -> take min per sector
        bins = np.array_split(ranges, self.num_sectors)
        # Conservative per-sector obstacle distance.
        sector_mins = np.array([float(np.min(b)) for b in bins], dtype=np.float32)

        # Estimate available space on the left and right sides.
        left_clearance = float(np.mean(sector_mins[3:7]))
        right_clearance = float(np.mean(sector_mins[11:15]))

        # Find the minimum obstacle distance on each side.
        left_min = float(np.min(sector_mins[3:7]))
        right_min = float(np.min(sector_mins[11:15]))

        # Front sectors (adjust indices if your 0-deg index is front vs rear)
        front_min = float(np.min(np.concatenate([sector_mins[:2], sector_mins[-2:]])))
        # Normalizes sectors to [0, 1] for model input.
        norm_sectors = sector_mins / self.lidar_max_range
        
        self._log_goal_event(
            text=(
                f"angle_min={scan.angle_min:.4f}, "
                f"angle_max={scan.angle_max:.4f}, "
                f"angle_increment={scan.angle_increment:.6f}, "
                f"range_min={scan.range_min:.3f}, "
                f"range_max={scan.range_max:.3f}, "
                f"lidar_max_range={self.lidar_max_range:.3f},"
                f"left={left_clearance:.2f}m, "
                f"right={right_clearance:.2f}m, "
                f"left_min={left_min:.2f}m, "
                f"right_min={right_min:.2f}m, "
            ),
            throttle_duration_sec=1.0,
        )
        
        # check lidar points
        # self._publish_sector_points(sector_mins, scan)

        return norm_sectors, front_min, left_min, right_min
    
    def _build_32d_features(
        self, dt: float, curr_v: float, curr_w: float, norm_sectors: np.ndarray
    ) -> np.ndarray | None:
        """Builds the 32-element feature vector expected by ObstacleCfCModel."""
        assert self.robot_pose is not None      # Ensures caller already verified pose availability.
        assert self.goal_xy is not None         # Ensures caller already verified goal availability.
        assert self.latest_plan is not None     # Ensures caller already verified plan availability.
        
        # Computes normalized distance and relative heading to goal.
        goal_dist_norm, goal_heading_norm = utils.compute_goal_xy_raw_norm(
            self.robot_pose,
            self.goal_xy,
            goal_max_dist=self.goal_max_dist,
        )
        
        # Samples lookahead points along /plan at 0.3, 0.6, and 1.0 m.
        lookahead = utils.compute_path_lookahead(
            self.latest_plan,
            self.robot_pose,
            distances=(0.3, 0.6, 1.0),
            lookahead_max_dist=self.lookahead_max_dist,
        )
        
        # Flattens lookahead features.
        lookahead_arr = np.asarray(lookahead, dtype=np.float32).reshape(-1)
        # Validates expected 9 lookahead values (3 distances x 3 coords/feats).
        if lookahead_arr.shape[0] != 9:
            return None

        # 2 goal features.
        goal_feat = np.array([goal_dist_norm, goal_heading_norm], dtype=np.float32)
        
        # Concatenates 3 + 18 + 2 + 9 = 32 features.
        return np.concatenate(
            [
                np.array([dt, curr_v, curr_w], dtype=np.float32),
                norm_sectors,
                goal_feat,
                lookahead_arr,
            ],
            axis=0,
        )
        
    def _select_avoid_direction(
        self,
        left_min_m: float,
        right_min_m: float,
        goal_bearing: float,
    ) -> float:
        """Select the safer turning direction based on LiDAR clearance."""

        # Require minimum clearance before selecting a turning direction.
        min_clearance = 0.35

        left_safe = left_min_m > min_clearance
        right_safe = right_min_m > min_clearance

        if left_safe and right_safe:
            # Choose the side with more available clearance.
            return 1.0 if left_min_m >= right_min_m else -1.0

        if left_safe:
            return 1.0

        if right_safe:
            return -1.0

        # Neither side is sufficiently clear.
        # Use goal bearing only as a fallback preference.
        if abs(goal_bearing) > 0.05:
            return 1.0 if goal_bearing > 0 else -1.0

        return 0.0

    @torch.no_grad()
    def _control_loop(self) -> None:
        """Main 20 Hz control tick: validate inputs -> check goal -> infer -> shield -> log/publish."""
        # Captures current tick timestamp.
        now = self.get_clock().now()
        
        # 1. Check that all required inputs are available.
        missing = [ # Collects names of any required inputs still None.
            name
            for name, val in [
                ("scan", self.latest_scan),
                ("odom", self.latest_odom),
                ("scan_time", self.last_scan_time),
                ("odom_time", self.last_odom_time),
                ("robot_pose", self.robot_pose),
                ("goal_xy", self.goal_xy),
                ("plan", self.latest_plan),
            ]
            if val is None
        ]

        # Waits safely until all sensors, localization, goal, and path are available.
        if missing:
            self._log_goal_event(
                text = f"Waiting for inputs: {', '.join(missing)}",
                throttle_duration_sec=2.0,
            )
            return

        # 2. Sensor timeout protection.
        scan_age = (now - self.last_scan_time).nanoseconds * 1e-9       # Elapsed time since last /scan.
        odom_age = (now - self.last_odom_time).nanoseconds * 1e-9       # Elapsed time since last /odom.
        if scan_age > self.sensor_timeout or odom_age > self.sensor_timeout:    # Stops and resets memory on stale data.
            self._log_goal_event(
                text = f"Sensor timeout; stopping and resetting CfC state.",
                level = "WARN",
            )
            self.hx = None          # Clears recurrent state across sensor dropout.
            self._publish_stop()    # Halts robot for safety.
            return

        # 3. Stop when the goal is reached.
        goal_tolerance = float(getattr(self, "goal_tolerance", 0.25))          # Reads active goal tolerance.
        yaw_tolerance = float(getattr(self, "yaw_tolerance", 0.25))            # Active yaw tolerance (rad).
        yaw_kp = float(getattr(self, "yaw_kp", 1.2))                           # Proportional gain for yaw alignment.
        min_turn_w = float(getattr(self, "min_turn_w", 0.15))                  # Minimum angular speed to overcome friction.
        
        rx, ry, ryaw = self.robot_pose                                         # Current robot (x, y).
        gx, gy, gyaw = self.goal_xy                                            # Target (x, y).
       
        raw_goal_dist_m = math.hypot(gx - rx, gy - ry)                      # Euclidean distance to goal.
        self.goal_dist_hist.append(raw_goal_dist_m)                         # Pushes sample into sliding window.
        goal_dist_m = sum(self.goal_dist_hist) / len(self.goal_dist_hist)   # Smoothed distance to prevent boundary flicker.
        stop_eps = 1e-3                                                     # Small floating-point margin for tolerance comparison.
        
        if self.goal_reached:
            self._publish_stop()
            return
                
        yaw_err = math.atan2(math.sin(gyaw - ryaw), math.cos(gyaw - ryaw))  # Wrapped shortest heading error in [-pi, pi].
        dist_ok = goal_dist_m <= (goal_tolerance + stop_eps)                # True when smoothed distance is within tolerance.
        yaw_ok = abs(yaw_err) <= yaw_tolerance                              # True when heading error is within tolerance.
        
        if dist_ok and yaw_ok:
            self.goal_reached = True                                        # Latches completion.
            self.aligning_yaw = False                                       # Clears yaw-alignment latch.
            self.has_explicit_goal_pose = False                             # Releases explicit lock for /plan fallback.
            self.hx = None                                                  # Clears recurrent state after leg.
            self._log_goal_event(
                text=(
                    f"Goal reached (smooth={goal_dist_m:.4f} m, raw={raw_goal_dist_m:.4f} m, "
                    f"yaw_err={math.degrees(yaw_err):+.1f} deg); stopping."
                )
            )
            self._publish_stop()
            return

        if dist_ok:
            self.aligning_yaw = True                                        # Distance matched; turn in place in Section 6.

        self._log_goal_event(
            text=(
                f"aligning_yaw={getattr(self, 'aligning_yaw', False)}, "
                f"dist={goal_dist_m:.3f}/{goal_tolerance + stop_eps:.3f}, "
                f"yaw_err={math.degrees(yaw_err):+.1f} deg"
            ),
            throttle_duration_sec=1.0,
            throttle_key="goal_state",
        )
        
        # 4. Compute dt and build the 32-D feature vector.\
        # Computes elapsed time since previous control tick.
        dt = (
            1.0 / self.control_hz
            if self.last_tick_time is None
            else (now - self.last_tick_time).nanoseconds * 1e-9
        )
        self.last_tick_time = now
        
        # Guards against clock jumps or long pauses.
        if dt <= 0.0 or dt > 0.5:
            self.hx = None
            dt = 1.0 / self.control_hz

        curr_v = float(self.latest_odom.twist.twist.linear.x)
        curr_w = float(self.latest_odom.twist.twist.angular.z)
        norm_sectors, front_min_m, left_min_m, right_min_m = self._extract_18_sectors(self.latest_scan)

        feat = self._build_32d_features(dt, curr_v, curr_w, norm_sectors)
        if feat is None or feat.shape[0] != self.in_features or not np.isfinite(feat).all():
            self._log_goal_event(
                text = f"Invalid feature vector; skipping step.",
                level = "WARN",
            )
            self.hx = None
            self._publish_stop()
            return

        # 5. Run CfC model inference.
        x_tensor = torch.from_numpy(feat).view(1, 1, self.in_features).to(self.device)
        predict_start = perf_counter()
        pred, self.hx = self.model(x_tensor, self.hx)
        predict_time_ms = (perf_counter() - predict_start) * 1000.0
        
        # Guard against non-finite model outputs before publishing velocity commands:
        # - torch.isfinite(pred).all(): verify all predicted values are finite.
        # - On NaN/Inf: discard the prediction, clear CfC hidden state (self.hx = None)
        #   to prevent error propagation, and immediately halt the robot.
        if not torch.isfinite(pred).all():
            self._log_goal_event(
                text="Invalid model output (NaN/Inf); stopping and resetting CfC state.",
                level="ERROR",
            )
            self.hx = None
            self._publish_stop()
            return

        raw_v = float(pred[0, -1, 0].item())
        raw_w = float(pred[0, -1, 1].item())

        # 6. Apply near-obstacle slowdown and emergency-stop safety envelope.
        if raw_v <= 0.02:
            self.low_v_steps += 1       # Increments stall streak when CfC outputs near-zero/negative forward speed.
        else:
            self.low_v_steps = 0        # Resets streak once forward motion recovers.
        
        stop_dist = max(float(getattr(self, "stop_dist", 0.22)), 0.22)
        slowdown_dist = max(float(getattr(self, "slowdown_dist", 0.45)), stop_dist + 0.15)
        near_goal_band = max(goal_tolerance + 0.20, 0.45)
        min_approach_v = 0.07
        dt_safe = max(float(dt), 1e-3)
        
        prev_cmd_w = float(getattr(self, "prev_cmd_w", 0.0))
        align_stall_ticks = int(getattr(self, "align_stall_ticks", 0))
        last_align_yaw = getattr(self, "last_align_yaw", None)
        
        def _smooth_w(target_w: float, alpha: float = 0.40, max_dw_per_s: float = 2.0) -> float:
            blended = alpha * target_w + (1.0 - alpha) * prev_cmd_w
            max_step = max_dw_per_s * dt_safe
            return float(np.clip(blended, prev_cmd_w - max_step, prev_cmd_w + max_step))
        
        # Output velocity message.
        cmd = TwistStamped()
        cmd.header.stamp = now.to_msg()
        cmd.header.frame_id = self.cmd_frame_id
        mode = "MODEL"
        
        large_yaw_stuck = (
            goal_dist_m > (goal_tolerance + stop_eps)
            and (
                abs(yaw_err) > math.radians(110.0)
                or self.low_v_steps >= int(self.control_hz * 1.5)  
                # Triggered after ~1.5 s of near-zero model forward velocity.
            )
        )
                
        # Trigger obstacle avoidance and latch the turning direction.
        goal_bearing = float(feat[22]) * math.pi

        if self.avoid_state == "NORMAL" and front_min_m < stop_dist:
            self.avoid_direction = self._select_avoid_direction(
                left_min_m,
                right_min_m,
                goal_bearing,
            )

            if self.avoid_direction != 0.0:
                self.avoid_state = "TURN"
                self.avoid_start_time = now
                self.align_stall_ticks = 0
                self.last_align_yaw = None
                
                self._log_goal_event(
                    text=(
                        f"[AVOID START] direction={self.avoid_direction:+.0f}, "
                        f"front={front_min_m:.2f}m, "
                        f"left={left_min_m:.2f}m, "
                        f"right={right_min_m:.2f}m"
                    )
                )
            else:
                self._log_goal_event(
                    text="[AVOID BLOCKED] Neither side has sufficient clearance.",
                    level="WARN",
                    throttle_duration_sec=1.0,
                )
        if self.avoid_state == "TURN":
            mode = "AVOID_TURN"

            # Calculate elapsed time since avoidance started.
            turn_elapsed = (
                (now - self.avoid_start_time).nanoseconds * 1e-9
                if self.avoid_start_time is not None
                else 0.0
            )

            # Exit TURN when the front path is sufficiently clear.
            if front_min_m > (stop_dist + 0.25):
                self.avoid_state = "AVOID"
                self._log_goal_event(
                    text=f"[AVOID TURN COMPLETE] front={front_min_m:.2f}m"
                )

            # Prevent indefinite rotation.
            elif turn_elapsed > 3.0:
                self.avoid_state = "NORMAL"
                self.avoid_direction = 0.0
                self.avoid_start_time = None

                self._log_goal_event(
                    text="[AVOID TIMEOUT] Resetting avoidance state.",
                    level="WARN",
                )

            if self.avoid_state == "TURN":
                cmd.twist.linear.x = 0.0
                target_w = float(np.clip(self.avoid_direction * 0.40, -self.max_w, self.max_w))
                cmd.twist.angular.z = _smooth_w(target_w, alpha=0.6, max_dw_per_s=3.5)
            else:
                cmd.twist.linear.x = 0.0
                cmd.twist.angular.z = 0.0
            
        elif getattr(self, "aligning_yaw", False):
            mode = "ALIGN_YAW"
            cmd.twist.linear.x = 0.0

            if abs(yaw_err) <= yaw_tolerance:
                self.goal_reached = True
                self.aligning_yaw = False
                self.has_explicit_goal_pose = False
                self.align_stall_ticks = 0
                self.last_align_yaw = None
                cmd.twist.angular.z = 0.0
            else:
                max_align_w = min(self.max_w, 0.55)
                w_cmd = float(np.clip(yaw_kp * yaw_err, -max_align_w, max_align_w))
                if abs(w_cmd) < min_turn_w:
                    w_cmd = math.copysign(min_turn_w, yaw_err)

                if last_align_yaw is not None:
                    dyaw = abs(math.atan2(math.sin(ryaw - last_align_yaw), math.cos(ryaw - last_align_yaw)))
                    if dyaw < math.radians(0.5) and abs(w_cmd) > 0.05:
                        align_stall_ticks += 1
                    else:
                        align_stall_ticks = 0
                last_align_yaw = ryaw
                self.align_stall_ticks = align_stall_ticks
                self.last_align_yaw = last_align_yaw

                if align_stall_ticks >= 12:  # ~0.6s @ 20Hz
                    self._log_goal_event(
                        text="ALIGN_YAW stall detected: robot_yaw not updating; check odom/AMCL/cmd_vel",
                        level="WARN",
                        throttle_duration_sec=1.0,
                    )
                    self.align_stall_ticks = 0
                    self.last_align_yaw = None
                    cmd.twist.angular.z = 0.0
                    self.prev_cmd_w = 0.0  
                else:
                    cmd.twist.angular.z = _smooth_w(w_cmd, alpha=0.40, max_dw_per_s=2.0)

        elif large_yaw_stuck:
            mode = "TURN_ASSIST"
            cmd.twist.linear.x = 0.0
            w_cmd = float(np.clip(yaw_kp * yaw_err, -self.max_w, self.max_w))
            if abs(yaw_err) > yaw_tolerance and abs(w_cmd) < min_turn_w:
                w_cmd = math.copysign(min_turn_w, yaw_err)
            cmd.twist.angular.z = _smooth_w(w_cmd, alpha=0.45, max_dw_per_s=2.5)
            
        elif front_min_m < slowdown_dist:
            # Proportional slowdown zone ahead of an obstacle.
            mode = "SLOW"
            ratio = (front_min_m - stop_dist) / (slowdown_dist - stop_dist)
            v_cap = max(0.05, self.max_v * float(np.clip(ratio, 0.0, 1.0)))
            cmd.twist.linear.x = float(np.clip(raw_v, 0.0, v_cap))
            cmd.twist.angular.z = float(np.clip(raw_w, -self.max_w, self.max_w))
        else:
            # Nominal region: clamp model output and assist final approach if needed.
            v_cmd = float(np.clip(raw_v, 0.0, self.max_v))
            if goal_tolerance < goal_dist_m <= near_goal_band and front_min_m > (stop_dist + 0.12):
                if v_cmd < min_approach_v:
                    mode = "NEAR_GOAL"
                    v_cmd = min_approach_v
            cmd.twist.linear.x = v_cmd
            cmd.twist.angular.z = float(np.clip(raw_w, -self.max_w, self.max_w))
        
        self._log_goal_event(
            text=(
                f"[{mode}] dist={goal_dist_m:.2f}m (raw={raw_goal_dist_m:.2f}m) "
                f"yaw_err={math.degrees(yaw_err):+.1f}deg front={front_min_m:.2f}m "
                f"raw=({raw_v:+.2f},{raw_w:+.2f}) -> cmd=({cmd.twist.linear.x:+.2f},{cmd.twist.angular.z:+.2f})"
            ),
            throttle_duration_sec=1.0,
        )
                    
        stamp_sec = now.nanoseconds * 1e-9
        feat_values = [f"{float(v):.6f}" for v in feat]
        
        lidar = self.latest_scan
        lidar_ranges_json = json.dumps([
            float(v) if math.isfinite(float(v)) else None
            for v in lidar.ranges
        ])

        self._csv_writer.writerow([
            f"{stamp_sec:.6f}",
            f"{predict_time_ms:.3f}",
            f"{dt:.6f}",
            f"{rx:.4f}",
            f"{ry:.4f}",
            f"{ryaw:.4f}",
            f"{gx:.4f}",
            f"{gy:.4f}",
            f"{gyaw:.4f}",
            f"{lidar.angle_min:.6f}",
            f"{lidar.angle_max:.6f}",
            f"{lidar.angle_increment:.6f}",
            f"{lidar.range_min:.4f}",
            f"{lidar.range_max:.4f}",
            len(lidar.ranges),
            lidar_ranges_json,
            f"{goal_dist_m:.4f}",
            f"{front_min_m:.4f}",
            f"{curr_v:.4f}",
            f"{curr_w:.4f}",
            f"{raw_v:.4f}",
            f"{raw_w:.4f}",
            mode,
            f"{cmd.twist.linear.x:.4f}",
            f"{cmd.twist.angular.z:.4f}",
            *feat_values,
        ])
    
        self._csv_rows_since_flush += 1
        if self._csv_rows_since_flush >= 20:
            self._csv_file.flush()
            self._csv_rows_since_flush = 0
        self.prev_cmd_w = float(cmd.twist.angular.z)
        
        self.cmd_pub.publish(cmd)
        
    def destroy_node(self) -> None:
        # close csv
        if getattr(self, "_csv_file", None) is not None and not self._csv_file.closed:
            try:
                self._csv_file.flush()
            finally:
                self._csv_file.close()
        
        # close log file
        if getattr(self, "_event_log_file", None) is not None and not self._event_log_file.closed:
            try:
                self._event_log_file.flush()
            finally:
                self._event_log_file.close()
        
        super().destroy_node()
        
def main(args=None):
    rclpy.init(args=args)
    
    node = LNNController()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node._publish_stop()
        node.destroy_node()
        rclpy.shutdown()