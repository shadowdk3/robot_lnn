import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped, PoseWithCovarianceStamped, PoseStamped
from nav_msgs.msg import Odometry, Path as NavPath
import math

from pathlib import Path
from ament_index_python.packages import get_package_share_directory

import torch
import numpy as np
import sys 
import csv
from datetime import datetime
from collections import deque

# train.py serializes TrainConfig while running as the "__main__" module.
# Register the equivalent class name here so older checkpoints can be loaded.
from scripts.train import TrainConfig
setattr(sys.modules["__main__"], "TrainConfig", TrainConfig)

from scripts.model import ObstacleCfCModel, load_model
from scripts import utils

SCRIPTS_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPTS_DIR.parent

class LNNController(Node):
    def __init__(self):
        super().__init__("LNN_controller")
        
        default_log = (
            PKG_DIR / "models" / "logs"
        )
        
        self._event_log_path = default_log / f"goal_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        self._event_log_file = open(self._event_log_path, mode="a", encoding="utf-8")
        self.get_logger().info(f"Logging goal events to: {self._event_log_path}")
        
        default_log.mkdir(parents=True, exist_ok=True)
        csv_path = default_log / f"control_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

        self._csv_file = open(csv_path, mode="w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        feature_headers = [f"f{i}" for i in range(32)]
        self._csv_writer.writerow([
            "stamp_sec",
            "dt",
            "goal_dist_m",
            "front_min_m",
            "curr_v",
            "curr_w",
            "raw_v",
            "raw_w",
            "cmd_v",
            "cmd_w",
            *feature_headers,
        ])
        self.get_logger().info(f"Logging control data to: {csv_path}")

        default_ckpt = str(
            Path(get_package_share_directory("robot_lnn"))
            / "models"
            / "cfc_autoncp_best.pt"
        )
                
        self.declare_parameter("goal_tolerance", 0.25)
        self.declare_parameter("ckpt_path", default_ckpt)
        self.declare_parameter("control_hz", 20.0)
        self.declare_parameter("max_v", 0.8)        # TurtleBot3 Burger safe cap (adjust to 0.26 for Waffle)
        self.declare_parameter("max_w", 1.0)
        self.declare_parameter("lidar_max_range", 5.0)
        self.declare_parameter("stop_dist", 0.22)    # Emergency front stop threshold (m)
        self.declare_parameter("sensor_timeout", 0.5)
        self.declare_parameter("cmd_frame_id", "base_link")
        self.declare_parameter("fallback_goal_from_plan", True)
        self.declare_parameter("num_sectors", 18)
        self.declare_parameter("max_range", 5.0)
        self.declare_parameter("goal_max_dist", 5.0)
        self.declare_parameter("lookahead_max_dist", 1.0)

        ckpt_path = Path(self.get_parameter("ckpt_path").value)
        self.control_hz = float(self.get_parameter("control_hz").value)
        self.max_v = float(self.get_parameter("max_v").value)
        self.max_w = float(self.get_parameter("max_w").value)
        self.lidar_max_range = float(self.get_parameter("lidar_max_range").value)
        self.stop_dist = float(self.get_parameter("stop_dist").value)
        self.sensor_timeout = float(self.get_parameter("sensor_timeout").value)
        self.cmd_frame_id = str(self.get_parameter("cmd_frame_id").value)
        self.fallback_goal_from_plan = bool(self.get_parameter("fallback_goal_from_plan").value)
        self.num_sectors = int(self.get_parameter("num_sectors").value)
        self.max_range = float(self.get_parameter("max_range").value)
        self.goal_max_dist = float(self.get_parameter("goal_max_dist").value)
        self.lookahead_max_dist = float(self.get_parameter("lookahead_max_dist").value)
        self.goal_tolerance = float(self.get_parameter("goal_tolerance").value)
        self.goal_reached = False
        self.goal_dist_hist: deque[float] = deque(maxlen=5)  # 20Hz 下約 0.25s 視窗
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.ckpt_cfg = load_model(ckpt_path, self.device)
        self.in_features = int(getattr(self.ckpt_cfg, "in_features", 32))
        
        self.hx: torch.Tensor | None = None
        self.latest_scan: LaserScan | None = None
        self.latest_odom: Odometry | None = None
        self.goal_xy: tuple[float, float, float] | None = None
        self.has_explicit_goal_pose: bool = False
        self.robot_pose: tuple[float, float, float] | None = None
        self.latest_plan: NavPath | None = None
        self.last_scan_time = None
        self.last_odom_time = None
        self.last_tick_time = None
        
        self.create_subscription(LaserScan, "/scan", self.scan_cb, 10)
        self.create_subscription(Odometry, "/odom", self.odom_cb, 10)
        # self.create_subscription(TwistStamped, "/cmd_vel_nav", self.nav_cb, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self.goal_cb, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, "/amcl_pose", self.amcl_cb, 10
        )
        self.create_subscription(NavPath, "/plan", self.plan_cb, 10)
        
        self.cmd_pub = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        
        self.timer = self.create_timer(1.0 / self.control_hz, self._control_loop)
        self.get_logger().info(f"Loaded {ckpt_path.name} on {self.device} @ {self.control_hz} Hz")
        
    def _log_goal_event(self, text: str) -> None:
        self.get_logger().info(text)
        stamp = self.get_clock().now().nanoseconds * 1e-9
        self._event_log_file.write(f"[{stamp:.6f}] {text}\n")
        self._event_log_file.flush()
    
    def scan_cb(self, msg: LaserScan):
        self.latest_scan = msg
        self.last_scan_time = self.get_clock().now()
        
    def odom_cb(self, msg: Odometry):
        # self.curr_v = float(msg.twist.twist.linear.x)
        # self.curr_w = float(msg.twist.twist.angular.z)
        self.latest_odom = msg
        self.last_odom_time = self.get_clock().now()
        
    def amcl_cb(self, msg: PoseWithCovarianceStamped) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        rx, ry = float(p.x), float(p.y)
        ryaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
        if math.isfinite(rx) and math.isfinite(ry) and math.isfinite(ryaw):
            self.robot_pose = (rx, ry, ryaw)

    def _set_goal(
        self,
        new_goal: tuple[float, float, float],
        source: str,
    #     *,
    #     is_explicit_goal: bool = False,
    #     reset_if_unchanged: bool = False,
    ) -> None:
        gx, gy, gyaw = new_goal
        
        if math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw):
            if self.goal_xy is None or (
                math.hypot(new_goal[0] - self.goal_xy[0], new_goal[1] - self.goal_xy[1])
                > 0.05
            ):
                self.hx = None
        self.goal_xy = new_goal
        self.goal_reached = False
        self.goal_dist_hist.clear()
        
        self.get_logger().info(f"[New goal set][{source}]: {self.goal_xy}")
        
    #     gx, gy, gyaw = new_goal
    #     goal_changed = (
    #         self.goal_xy is None
    #         or math.hypot(gx - self.goal_xy[0], gy - self.goal_xy[1]) > 0.05
    #         or abs(math.atan2(math.sin(gyaw - self.goal_xy[2]), math.cos(gyaw - self.goal_xy[2]))) > 0.15
    #     )

    #     if goal_changed:
    #         self.hx = None
    #         self.last_tick_time = None
    #         self.goal_dist_hist.clear()
    #         self.goal_reached = False
    #         self.goal_xy = new_goal
    #         if is_explicit_goal:
    #             self.has_explicit_goal_pose = True
    #         self.get_logger().info(f"[New goal set][{source}]: {self.goal_xy}")
    #     elif reset_if_unchanged:
    #         # 僅在明確重送同一目標時才清狀態（例如手動重送 /goal_pose）
    #         self.goal_dist_hist.clear()
    #         self.goal_reached = False
    #         self.goal_xy = new_goal
    #         if is_explicit_goal:
    #             self.has_explicit_goal_pose = True
    #         self.get_logger().info(f"[Goal re-sent][{source}]: {self.goal_xy}")
    #     else:
    #         # Nav2 路徑微調但終點沒變：更新 yaw/座標即可，保留 goal_reached 與 hx
    #         self.goal_xy = new_goal
            
    def plan_cb(self, msg: NavPath) -> None:
        if len(msg.poses) < 2:
            return
        self.latest_plan = msg
        
        if self.fallback_goal_from_plan and not self.has_explicit_goal_pose:
            last_pose = msg.poses[-1].pose
            gx = float(last_pose.position.x)
            gy = float(last_pose.position.y)
            q = last_pose.orientation
            gyaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
           
            self._set_goal(
                new_goal = (gx, gy, gyaw), 
                source = "plan_cb",
                )
            # if math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw):
            #     self.goal_xy = (gx, gy, gyaw)
            #     self.goal_reached = False
            #     self.goal_dist_hist.clear()
            #     self.get_logger().info(f"[New goal set][plan_cb]: {self.goal_xy}")

                
    def goal_cb(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        gx, gy = float(p.x), float(p.y)
        gyaw = utils.yaw_from_quat(q.x, q.y, q.z, q.w)
        self._set_goal(
            new_goal = (gx, gy, gyaw), 
            source = "goal_cb",
            )
        self.has_explicit_goal_pose = True
        
        # if math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw):
        #     new_goal = (gx, gy, gyaw)
        #     if self.goal_xy is None or (
        #         math.hypot(new_goal[0] - self.goal_xy[0], new_goal[1] - self.goal_xy[1])
        #         > 0.05
        #     ):
        #         self.hx = None
        #     self.goal_xy = new_goal
        #     self.has_explicit_goal_pose = True
        #     self.goal_reached = False
        #     self.goal_dist_hist.clear()
        #     self.get_logger().info(f"[New goal set][goal_cb]: {self.goal_xy}")
            
    def _publish_stop(self) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.cmd_frame_id
        self.cmd_pub.publish(msg)
    
    def _extract_18_sectors(self, scan: LaserScan) -> tuple[np.ndarray, float]:
        """Convert 360-deg LaserScan into 18 normalized sectors matching your training pipeline."""
        ranges = np.asarray(scan.ranges, dtype=np.float32)
        ranges = np.nan_to_num(
            ranges,
            nan=self.lidar_max_range,
            posinf=self.lidar_max_range,
            neginf=0.0,
        )
        ranges = np.clip(ranges, scan.range_min, self.lidar_max_range)

        # Split into 18 equal angular bins (20 deg each) -> take min per sector
        bins = np.array_split(ranges, 18)
        sector_mins = np.array([float(np.min(b)) for b in bins], dtype=np.float32)

        # Front sectors (adjust indices if your 0-deg index is front vs rear)
        front_min = float(np.min(np.concatenate([sector_mins[:2], sector_mins[-2:]])))
        norm_sectors = sector_mins / self.lidar_max_range
        return norm_sectors, front_min
    
    def _build_32d_features(
        self, dt: float, curr_v: float, curr_w: float, norm_sectors: np.ndarray
    ) -> np.ndarray | None:
        assert self.robot_pose is not None
        assert self.goal_xy is not None
        assert self.latest_plan is not None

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
            return None

        goal_feat = np.array([goal_dist_norm, goal_heading_norm], dtype=np.float32)
        return np.concatenate(
            [
                np.array([dt, curr_v, curr_w], dtype=np.float32),
                norm_sectors,
                goal_feat,
                lookahead_arr,
            ],
            axis=0,
        )
        
    # @torch.no_grad()
    # def _control_loop(self) -> None:
    #     now = self.get_clock().now()
        
    #     missing = [
    #         name
    #         for name, val in [
    #             ("scan", self.latest_scan),
    #             ("odom", self.latest_odom),
    #             ("scan_time", self.last_scan_time),
    #             ("odom_time", self.last_odom_time),
    #             ("robot_pose", self.robot_pose),
    #             ("goal_xy", self.goal_xy),
    #             ("plan", self.latest_plan),
    #         ]
    #         if val is None
    #     ]
        
    #     if (
    #         self.latest_scan is None
    #         or self.latest_odom is None
    #         or self.last_scan_time is None
    #         or self.last_odom_time is None
    #         or self.robot_pose is None
    #         or self.goal_xy is None
    #         or self.latest_plan is None
    #     ):
    #         # if missing:
    #         self.get_logger().info(
    #             f"Waiting for inputs: {', '.join(missing)}",
    #             throttle_duration_sec=2.0,
    #         )
            
    #     # if self.latest_scan is None or self.latest_odom is None:
    #         return
        
    #     scan_age = (now - self.last_scan_time).nanoseconds * 1e-9
    #     odom_age = (now - self.last_odom_time).nanoseconds * 1e-9
        
    #     # check data time
    #     if scan_age > self.sensor_timeout or odom_age > self.sensor_timeout:
    #         self.get_logger().warn("Sensor timeout; stopping robot and resetting CfC state.")
    #         self.hx = None
    #         self._publish_stop()
    #         return
        
    #     # Goal-reached stop guard (requires self.goal_tolerance and self.goal_reached in __init__)
    #     goal_tolerance = float(getattr(self, "goal_tolerance", 0.18))
    #     rx, ry, _ = self.robot_pose
    #     gx, gy, _ = self.goal_xy
    #     goal_dist_m = math.hypot(gx - rx, gy - ry)
        
    #     if goal_dist_m <= goal_tolerance:
    #         if not getattr(self, "goal_reached", False):
    #             self.get_logger().info(
    #                 f"Goal reached (dist={goal_dist_m:.3f} m <= {goal_tolerance:.3f} m); stopping."
    #             )
    #             self.goal_reached = True
    #             self.hx = None
    #         self._publish_stop()
    #         return
        
    #     # get time different between two data
    #     dt = (
    #         1.0 / self.control_hz
    #         if self.last_tick_time is None
    #         else (now - self.last_tick_time).nanoseconds * 1e-9
    #     )
        
    #     # update time 
    #     self.last_tick_time = now
        
    #     if dt <= 0.0 or dt > 0.5:
    #         # Reset recurrent state if loop stalled
    #         self.hx = None
    #         dt = 1.0 / self.control_hz
            
    #     curr_v = float(self.latest_odom.twist.twist.linear.x)
    #     curr_w = float(self.latest_odom.twist.twist.angular.z)
    #     norm_sectors, front_min = self._extract_18_sectors(self.latest_scan)
    #     front_min_m = front_min * self.lidar_max_range
        
    #     feat = self._build_32d_features(dt, curr_v, curr_w, norm_sectors)
    #     if feat is None or feat.shape[0] != self.in_features or not np.isfinite(feat).all():
    #         self.get_logger().warn(
    #             f"Invalid feature vector (expected {self.in_features}); skipping step."
    #         )
    #         return
        
    #     # convert into tensor
    #     x_tensor = torch.from_numpy(feat).view(1, 1, self.in_features).to(self.device)
        
    #     pred, self.hx = self.model(x_tensor, self.hx)
    #     raw_v = float(pred[0, -1, 0].item())
    #     raw_w = float(pred[0, -1, 1].item())
        
    #     # Safety envelope + emergency collision guard
    #     cmd = TwistStamped()
    #     cmd.header.stamp = self.get_clock().now().to_msg()
    #     cmd.header.frame_id = self.cmd_frame_id

    #     # if front_min_m < self.stop_dist:
    #     #     cmd.twist.linear.x = 0.0
    #     #     cmd.twist.angular.z = float(
    #     #         np.clip(raw_w if abs(raw_w) > 0.2 else 0.6, -self.max_w, self.max_w)
    #     #     )
    #     # else:
    #     #     cmd.twist.linear.x = float(np.clip(raw_v, 0.0, self.max_v))
    #     #     cmd.twist.angular.z = float(np.clip(raw_w, -self.max_w, self.max_w))

    #     slowdown_dist = 0.55
    #     stop_dist = max(self.stop_dist, 0.32)

    #     if front_min_m < stop_dist:
    #         cmd.twist.linear.x = 0.0
    #         # 往障礙物反方向／較開闊的一側轉向（若 raw_w 方向太小則給一個明確轉向角速度）
    #         turn_w = raw_w if abs(raw_w) > 0.35 else 0.65
    #         cmd.twist.angular.z = float(np.clip(turn_w, -self.max_w, self.max_w))
    #     elif front_min_m < slowdown_dist:
    #         scale = (front_min_m - stop_dist) / (slowdown_dist - stop_dist)
    #         v_cap = max(0.05, self.max_v * float(np.clip(scale, 0.0, 1.0)))
    #         cmd.twist.linear.x = float(np.clip(raw_v, 0.0, v_cap))
    #         cmd.twist.angular.z = float(np.clip(raw_w, -self.max_w, self.max_w))
    #     else:
    #         cmd.twist.linear.x = float(np.clip(raw_v, 0.0, self.max_v))
    #         cmd.twist.angular.z = float(np.clip(raw_w, -self.max_w, self.max_w))
    
    #     self.get_logger().info(
    #         f"dist={goal_dist_m:.2f}m front={front_min_m:.2f}m "
    #         f"raw=({raw_v:+.2f},{raw_w:+.2f}) -> cmd=({cmd.twist.linear.x:+.2f},{cmd.twist.angular.z:+.2f})",
    #         throttle_duration_sec=1.0,
    #     )
        
    #     stamp_sec = now.nanoseconds * 1e-9
    #     self._csv_writer.writerow([
    #         f"{stamp_sec:.6f}",
    #         f"{dt:.6f}",
    #         f"{goal_dist_m:.4f}",
    #         f"{front_min_m:.4f}",
    #         f"{curr_v:.4f}",
    #         f"{curr_w:.4f}",
    #         f"{raw_v:.4f}",
    #         f"{raw_w:.4f}",
    #         f"{cmd.twist.linear.x:.4f}",
    #         f"{cmd.twist.angular.z:.4f}",
    #     ])

    #     self.cmd_pub.publish(cmd)

    @torch.no_grad()
    def _control_loop(self) -> None:
        now = self.get_clock().now()

        # 1. 檢查必要輸入是否都已就緒
        missing = [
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
        if missing:
            self.get_logger().info(
                f"Waiting for inputs: {', '.join(missing)}",
                throttle_duration_sec=2.0,
            )
            return

        # 2. 感測器逾時保護
        scan_age = (now - self.last_scan_time).nanoseconds * 1e-9
        odom_age = (now - self.last_odom_time).nanoseconds * 1e-9
        if scan_age > self.sensor_timeout or odom_age > self.sensor_timeout:
            self.get_logger().warn("Sensor timeout; stopping and resetting CfC state.")
            self.hx = None
            self._publish_stop()
            return

        # 3. 抵達目標停機
        goal_tolerance = float(getattr(self, "goal_tolerance", 0.25))
        rx, ry, _ = self.robot_pose
        gx, gy, _ = self.goal_xy
        raw_goal_dist_m = math.hypot(gx - rx, gy - ry)
        self.goal_dist_hist.append(raw_goal_dist_m)
        # goal_dist_m = math.hypot(gx - rx, gy - ry)
        goal_dist_m = sum(self.goal_dist_hist) / len(self.goal_dist_hist)
        stop_eps = 1e-3
        
        self.get_logger().info(
            f"goal_reached: {self.goal_reached}, {goal_dist_m}, {goal_tolerance + stop_eps}"
        )
        
        if self.goal_reached or goal_dist_m <= (goal_tolerance + stop_eps):
            if not self.goal_reached:
                # self.get_logger().info(
                #     f"Goal reached (dist={goal_dist_m:.3f} m <= {goal_tolerance:.3f} m); stopping."
                # )
                self.get_logger().info(
                    f"Goal reached (smooth={goal_dist_m:.4f} m, raw={raw_goal_dist_m:.4f} m <= {goal_tolerance:.3f} m); stopping."
                )
                self.goal_reached = True
                self.has_explicit_goal_pose = False 
                self.hx = None
            self._publish_stop()
            return
        
        # 4. 計算 dt 與組裝 32 維特徵
        dt = (
            1.0 / self.control_hz
            if self.last_tick_time is None
            else (now - self.last_tick_time).nanoseconds * 1e-9
        )
        self.last_tick_time = now
        if dt <= 0.0 or dt > 0.5:
            self.hx = None
            dt = 1.0 / self.control_hz

        curr_v = float(self.latest_odom.twist.twist.linear.x)
        curr_w = float(self.latest_odom.twist.twist.angular.z)
        norm_sectors, front_min_m = self._extract_18_sectors(self.latest_scan)

        feat = self._build_32d_features(dt, curr_v, curr_w, norm_sectors)
        if feat is None or feat.shape[0] != self.in_features or not np.isfinite(feat).all():
            self.get_logger().warn("Invalid feature vector; skipping step.")
            return

        # 5. CfC 模型推論
        x_tensor = torch.from_numpy(feat).view(1, 1, self.in_features).to(self.device)
        pred, self.hx = self.model(x_tensor, self.hx)
        raw_v = float(pred[0, -1, 0].item())
        raw_w = float(pred[0, -1, 1].item())

        # 6. 近障減速與急停安全包絡
        stop_dist = max(float(getattr(self, "stop_dist", 0.22)), 0.22)
        slowdown_dist = max(float(getattr(self, "slowdown_dist", 0.45)), stop_dist + 0.15)
        near_goal_band = max(goal_tolerance + 0.20, 0.45)
        min_approach_v = 0.07
        
        cmd = TwistStamped()
        cmd.header.stamp = now.to_msg()
        cmd.header.frame_id = self.cmd_frame_id
        mode = "MODEL"
        
        if front_min_m < stop_dist:
            mode = "STOP_TURN"
            cmd.twist.linear.x = 0.0
            turn_w = raw_w if abs(raw_w) > 0.35 else 0.60
            cmd.twist.angular.z = float(np.clip(turn_w, -self.max_w, self.max_w))
        elif front_min_m < slowdown_dist:
            mode = "SLOW"
            ratio = (front_min_m - stop_dist) / (slowdown_dist - stop_dist)
            v_cap = max(0.05, self.max_v * float(np.clip(ratio, 0.0, 1.0)))
            cmd.twist.linear.x = float(np.clip(raw_v, 0.0, v_cap))
            cmd.twist.angular.z = float(np.clip(raw_w, -self.max_w, self.max_w))
        else:
            v_cmd = float(np.clip(raw_v, 0.0, self.max_v))
            if goal_tolerance < goal_dist_m <= near_goal_band and front_min_m > (stop_dist + 0.12):
                if v_cmd < min_approach_v:
                    mode = "NEAR_GOAL"
                    v_cmd = min_approach_v
                # v_cmd = max(v_cmd, min_approach_v)
            cmd.twist.linear.x = v_cmd
            cmd.twist.angular.z = float(np.clip(raw_w, -self.max_w, self.max_w))

        self.get_logger().info(
            f"[{mode}] dist={goal_dist_m:.2f}m (raw={raw_goal_dist_m:.2f}m) front={front_min_m:.2f}m "
            f"raw=({raw_v:+.2f},{raw_w:+.2f}) -> cmd=({cmd.twist.linear.x:+.2f},{cmd.twist.angular.z:+.2f})",
            throttle_duration_sec=1.0,
        )
        
        # self.get_logger().info(
        #     f"dist={goal_dist_m:.2f}m front={front_min_m:.2f}m "
        #     f"raw=({raw_v:+.2f},{raw_w:+.2f}) -> cmd=({cmd.twist.linear.x:+.2f},{cmd.twist.angular.z:+.2f})",
        #     throttle_duration_sec=1.0,
        # )
        
        stamp_sec = now.nanoseconds * 1e-9
        feat_values = [f"{float(v):.6f}" for v in feat]
        self._csv_writer.writerow([
            f"{stamp_sec:.6f}",
            f"{dt:.6f}",
            f"{goal_dist_m:.4f}",
            f"{front_min_m:.4f}",
            f"{curr_v:.4f}",
            f"{curr_w:.4f}",
            f"{raw_v:.4f}",
            f"{raw_w:.4f}",
            f"{cmd.twist.linear.x:.4f}",
            f"{cmd.twist.angular.z:.4f}",
            *feat_values,
        ])
    
        self.cmd_pub.publish(cmd)
        
    def destroy_node(self) -> None:
        if getattr(self, "_csv_file", None) is not None and not self._csv_file.closed:
            try:
                self._csv_file.flush()
            finally:
                self._csv_file.close()
        super().destroy_node()
        
def main(args=None):
    rclpy.init(args=args)
    
    # record_dir = ensure_package_record_dir("record_data")
    # next_idx, next_save_path = build_next_episode_path(record_dir)
    
    node = LNNController()
    
    # inspect_ep001_format(record_dir, logger=node.get_logger())
    # node.get_logger().info(f"Next episode index: {next_idx} -> saving to {next_save_path}")
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node._publish_stop()
        node.destroy_node()
        rclpy.shutdown()