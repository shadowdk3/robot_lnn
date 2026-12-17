import json
import math
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import Buffer, TransformException, TransformListener


def yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    """Convert planar yaw (rad) to (qx, qy, qz, qw)."""
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def build_tangent_waypoints(
    coords: List[Tuple[float, float]],
) -> List[Tuple[float, float, float]]:
    """Assign each waypoint a yaw pointing toward the next waypoint."""
    if not coords:
        return []
    waypoints: List[Tuple[float, float, float]] = []
    last_yaw = 0.0
    for i, (x, y) in enumerate(coords):
        if i < len(coords) - 1:
            nx, ny = coords[i + 1]
            last_yaw = math.atan2(ny - y, nx - x)
        waypoints.append((x, y, last_yaw))
    return waypoints

def load_pattern_config(
    config_path: str,
    pattern_name: Optional[str],
    direction: Optional[str],
) -> Tuple[str, str, Dict[str, Any]]:
    """Load and validate a pattern entry from JSON config."""
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config JSON not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    patterns = data.get("patterns")
    if not isinstance(patterns, dict) or not patterns:
        raise ValueError(f"JSON '{path}' must contain a non-empty 'patterns' object.")

    selected_pattern = (
        pattern_name
        if pattern_name
        else str(data.get("default_pattern", next(iter(patterns.keys()))))
    )
    if selected_pattern not in patterns:
        raise KeyError(
            f"Pattern '{selected_pattern}' not found in '{path}'. "
            f"Available: {list(patterns.keys())}"
        )

    selected_direction = (
        direction if direction else str(data.get("default_direction", "forward"))
    ).lower()
    if selected_direction not in ("forward", "reverse"):
        raise ValueError("direction must be 'forward' or 'reverse'.")

    cfg = patterns[selected_pattern]
    raw_coords = cfg.get("coords")
    if not isinstance(raw_coords, list) or len(raw_coords) == 0:
        raise ValueError(f"Pattern '{selected_pattern}' must define non-empty 'coords'.")

    coords: List[Tuple[float, float]] = []
    for pt in raw_coords:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"Invalid coordinate pair in '{selected_pattern}': {pt}")
        coords.append((float(pt[0]), float(pt[1])))

    default_handoff = float(cfg.get("default_handoff", 0.55))
    raw_handoff = cfg.get("handoff_dist")
    if raw_handoff is None:
        handoff_list = [default_handoff] * len(coords)
    else:
        if not isinstance(raw_handoff, list) or len(raw_handoff) != len(coords):
            raise ValueError(
                f"'handoff_dist' length ({len(raw_handoff) if isinstance(raw_handoff, list) else 'invalid'}) "
                f"must match 'coords' length ({len(coords)}) in '{selected_pattern}'."
            )
        handoff_list = [float(d) for d in raw_handoff]
            
    min_elapsed_sec = float(cfg.get("min_elapsed_sec", 0.25))

    if selected_direction == "reverse":
        coords.reverse()
        raw_reverse_handoff = cfg.get("reverse_handoff_dist")
        handoff_list = [float(d) for d in raw_reverse_handoff]
        handoff_list.reverse()

    return (
        selected_pattern,
        selected_direction,
        {
            "coords": coords,
            "handoff_dist": handoff_list,
            "default_handoff": default_handoff,
            "min_elapsed_sec": min_elapsed_sec,
        },
    )
    
class SmoothWaypointRunner(Node):
    def __init__(self) -> None:
        super().__init__("smooth_waypoint_runner")
        
        default_json = str(Path(__file__).with_name("waypoints_config.json"))
        self.declare_parameter("config_path", default_json)
        self.declare_parameter("pattern", "")
        self.declare_parameter("direction", "")
        
        config_path = str(self.get_parameter("config_path").value)
        pattern_param = str(self.get_parameter("pattern").value).strip() or None
        direction_param = str(self.get_parameter("direction").value).strip() or None
        
        self.pattern_name, self.direction, cfg = load_pattern_config(
            config_path=config_path,
            pattern_name=pattern_param,
            direction=direction_param,
        )
        
        self.waypoints = build_tangent_waypoints(cfg["coords"])
        self.default_handoff_dist: float = cfg["default_handoff"]
        self.per_wp_handoff_dist: List[float] = cfg["handoff_dist"]
        self.min_elapsed_sec: float = cfg["min_elapsed_sec"]
        
        # raw_coords: List[Tuple[float, float]] = [
        #     (1.4388773441314697, 2.287998676300049),
        #     (1.7800, 2.4500),
        #     (2.4573426246643066, 2.1252822875976562),
        #     (2.086310863494873, 1.4756402969360352),
        #     (1.9941, 1.3860),
        #     (2.1973750591278076, 0.5713937282562256),
        #     (3.0505552291870117, 0.9769381880760193),
        #     (2.8319947719573975, 1.3983533382415771),
        # ]
        
        # self.waypoints = build_tangent_waypoints(raw_coords)

        # # 可依實際速度與轉彎半徑調整
        # self.handoff_dist: float = 0.55
        # self.min_elapsed_sec: float = 0.25
        # self.per_wp_handoff_dist: List[float] = [
        #     0.75,  # WP1: 上爬段提前切向過渡點
        #     0.65,  # WP2: 弧線頂部順接往東南
        #     0.75,  # WP3
        #     0.65,  # WP4
        #     0.65,  # WP5
        #     0.55,  # WP6
        #     0.65,  # WP7
        #     0.35,  # WP8 (最後一點由 Nav2 收斂，不會提前 handoff)
        # ]
        self.base_frames: Tuple[str, ...] = ("base_footprint", "base_link")

        self.get_logger().info(
            f"Config='{config_path}' | pattern='{self.pattern_name}' | "
            f"direction='{self.direction}' | waypoints={len(self.waypoints)}"
        )
        
        self.current_xy: Optional[Tuple[float, float]] = None
        self.idx: int = 0
        self.goal_sent_time = None
        self.goal_in_flight: bool = False
        self.done: bool = False
        self._logged_waiting_server: bool = False
        self._logged_waiting_pose: bool = False

        self.nav_client = ActionClient(self, NavigateToPose, "/navigate_to_pose")

        # 相容 AMCL 常見 QoS（TRANSIENT_LOCAL / VOLATILE）
        amcl_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            PoseWithCovarianceStamped,
            "/amcl_pose",
            self._cov_pose_cb,
            amcl_qos,
        )
        self.create_subscription(
            PoseWithCovarianceStamped,
            "/pose",
            self._cov_pose_cb,
            10,
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.timer = self.create_timer(0.05, self._tick)  # 20 Hz

    def _get_handoff_dist(self, wp_idx: int) -> float:
        if wp_idx < len(self.per_wp_handoff_dist):
            return float(self.per_wp_handoff_dist[wp_idx])
        return self.default_handoff_dist
    
    def _cov_pose_cb(self, msg: PoseWithCovarianceStamped) -> None:
        p = msg.pose.pose.position
        self.current_xy = (float(p.x), float(p.y))

    def _update_xy_from_tf(self) -> None:
        for child_frame in self.base_frames:
            try:
                tf = self.tf_buffer.lookup_transform(
                    "map",
                    child_frame,
                    rclpy.time.Time(),
                )
                t = tf.transform.translation
                self.current_xy = (float(t.x), float(t.y))
                return
            except TransformException:
                continue

    def _make_goal_msg(self, x: float, y: float, yaw: float) -> NavigateToPose.Goal:
        qx, qy, qz, qw = yaw_to_quat(yaw)
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = 0.0
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw

        goal = NavigateToPose.Goal()
        goal.pose = pose
        return goal

    def _send_current_waypoint(self) -> None:
        if self.idx >= len(self.waypoints):
            self.get_logger().info("All waypoints completed.")
            self.done = True
            return

        x, y, yaw = self.waypoints[self.idx]
        goal_msg = self._make_goal_msg(x, y, yaw)
        sent_idx = self.idx
        self.goal_sent_time = self.get_clock().now()
        self.goal_in_flight = True

        self.get_logger().info(
            f"Send WP {sent_idx + 1}/{len(self.waypoints)}: "
            f"({x:.3f}, {y:.3f}), yaw={math.degrees(yaw):.1f} deg, "
            f"handoff={self._get_handoff_dist(sent_idx):.2f}m"
        )
        
        send_future = self.nav_client.send_goal_async(goal_msg)
        send_future.add_done_callback(
            lambda fut, wp_idx=sent_idx: self._on_goal_response(fut, wp_idx)
        )

    def _on_goal_response(self, future, wp_idx: int) -> None:
        try:
            goal_handle = future.result()
        except Exception as exc:
            self.get_logger().error(f"WP {wp_idx + 1} send_goal exception: {exc}")
            self.goal_in_flight = False
            return

        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().warning(f"WP {wp_idx + 1} rejected by Nav2.")
            self.goal_in_flight = False
            return

        # 只有當它仍是當前目標，且是最後一個航點時才等結果結束
        if wp_idx == self.idx and wp_idx == len(self.waypoints) - 1:
            result_future = goal_handle.get_result_async()
            result_future.add_done_callback(
                lambda fut, idx=wp_idx: self._on_final_result(fut, idx)
            )

    def _on_final_result(self, future, wp_idx: int) -> None:
        if wp_idx != self.idx:
            return
        try:
            res = future.result()
            status = res.status
        except Exception as exc:
            self.get_logger().error(f"Final WP {wp_idx + 1} result error: {exc}")
            status = -1

        self.goal_in_flight = False
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("Final waypoint reached successfully.")
            self.done = True
        else:
            self.get_logger().warning(f"Final waypoint ended with status={status}.")
            self.done = True

    def _tick(self) -> None:
        if self.done:
            return

        if not self.nav_client.server_is_ready():
            if not self._logged_waiting_server:
                self.get_logger().info("Waiting for /navigate_to_pose action server...")
                self._logged_waiting_server = True
            return
        self._logged_waiting_server = False

        self._update_xy_from_tf()
        if self.current_xy is None:
            if not self._logged_waiting_pose:
                self.get_logger().info("Waiting for robot pose (/amcl_pose, /pose, or map->base TF)...")
                self._logged_waiting_pose = True
            return
        self._logged_waiting_pose = False

        # 尚未送出第一個航點
        if not self.goal_in_flight or self.goal_sent_time is None:
            self._send_current_waypoint()
            return

        # 最後一點不提前 handoff，交由 Nav2 收斂
        if self.idx >= len(self.waypoints) - 1:
            return

        elapsed = (self.get_clock().now() - self.goal_sent_time).nanoseconds * 1e-9
        if elapsed < self.min_elapsed_sec:
            return

        gx, gy, _ = self.waypoints[self.idx]
        cx, cy = self.current_xy
        dist = math.hypot(gx - cx, gy - cy)

        # if dist <= self.handoff_dist:
        if dist <= self._get_handoff_dist(self.idx):
            self.idx += 1
            self._send_current_waypoint()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SmoothWaypointRunner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()