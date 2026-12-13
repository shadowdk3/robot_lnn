# 在 ROS 2 搭配 Nav2 時，取得機器人在 map 座標系下目前位姿最可靠的方式，是透過 tf2_ros 查詢 map 到 base_link（或 base_footprint）的座標轉換。相比只訂閱 /amcl_pose，直接查 TF2 能即時反映 Nav2 實際使用的轉換樹，定位與里程計更新也更一致。
# 透過 TF2 讀取 map 座標系位姿的步驟

#     在 __init__ 建立 Buffer 與 TransformListener
#     在節點初始化時建立 tf2_ros.Buffer() 與 tf2_ros.TransformListener(self.tf_buffer, self)，用來查詢 /tf 與 /tf_static 的座標關係。可用 ros2 run tf2_ros tf2_echo map base_link 確認終端機有持續印出 Translation 與 Rotation。

#     在 Timer 或 Callback 中用 Time() 查最新轉換
#     呼叫 self.tf_buffer.lookup_transform("map", "base_link", rclpy.time.Time())（Time() 代表最新可用的 transform），並包在 try ... except TransformException 中，避免 TF 短暫延遲導致節點噴錯中斷。

#     取出 (x, y) 並將四元數轉成平面 yaw
#     從 transform.translation 取得 x 與 y，再透過 math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)) 將 transform.rotation 轉成弧度 yaw（逆時針轉 90 度約為 +1.57 rad / +90°）。
    
    
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener


class MapPoseQuatReader(Node):
    def __init__(self, target_frame: str = "map", base_frame: str = "base_link"):
        super().__init__("map_pose_quat_reader")
        self.target_frame = target_frame
        self.base_frame = base_frame
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(0.05, self.timer_cb)

    def get_robot_pose_quat_in_map(
        self,
    ) -> tuple[float, float, tuple[float, float, float, float]] | None:
        try:
            trans = self.tf_buffer.lookup_transform(
                self.target_frame,
                self.base_frame,
                Time(),
            )
        except TransformException as ex:
            self.get_logger().warning(
                f"TF lookup {self.target_frame} -> {self.base_frame} failed: {ex}",
                throttle_duration_sec=2.0,
            )
            return None

        pos = trans.transform.translation
        q = trans.transform.rotation
        quat = (float(q.x), float(q.y), float(q.z), float(q.w))
        return float(pos.x), float(pos.y), quat

    def timer_cb(self):
        pose = self.get_robot_pose_quat_in_map()
        if pose is not None:
            x, y, (qx, qy, qz, qw) = pose
            self.get_logger().info(
                f"pos=({x:.4f}, {y:.4f}) | q=({qx:.4f}, {qy:.4f}, {qz:.4f}, {qw:.4f})",
                throttle_duration_sec=0.05,
            )


def main(args=None):
    rclpy.init(args=args)
    node = MapPoseQuatReader(target_frame="map", base_frame="base_link")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()