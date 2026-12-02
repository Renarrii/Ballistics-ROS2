from typing import Any, List, Optional, Sequence, Tuple
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String

from ballistics.biomechanics import calculate_angle

POSE_CONNECTIONS: List[Tuple[int, int]] = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
]


class PoseEstimatorNode(Node):
    """ROS 2 node estimating pose landmarks and extracting shot biomechanics."""

    def __init__(self) -> None:
        """Initializes the pose landmarker, shot state, and ROS 2 interfaces."""
        super().__init__('pose_estimator_node')
        self.declare_parameter('pose_model_path', '/ros2_ws/pose_landmarker_lite.task')
        pose_model_path = self.get_parameter('pose_model_path').get_parameter_value().string_value

        base_options = mp_python.BaseOptions(model_asset_path=pose_model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

        self.dip1: float = 360.0
        self.release_angle1: float = 0.0
        self.dip_time: float = 0.0
        self.release_time: float = 0.0
        self.last_verdict: str = 'Waiting...'
        self.kinetic_chain_status: str = 'Waiting...'

        self.subscription = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10
        )
        self.verdict_sub = self.create_subscription(
            String, '/shot/verdict', self.verdict_callback, 10
        )
        self.features_pub = self.create_publisher(
            Float32MultiArray, '/shot/features', 10
        )
        self.annotated_pub = self.create_publisher(
            Image, '/pose/image_annotated', 10
        )
        self.get_logger().info('PoseEstimatorNode ready, listening on /camera/image_raw.')

    def verdict_callback(self, msg: String) -> None:
        """Updates the latest shot classification verdict."""
        self.last_verdict = msg.data

    def evaluate_kinetic_chain(self) -> str:
        """Evaluates kinetic chain timing between knee dip and elbow release."""
        if self.dip_time == 0.0 or self.release_time == 0.0:
            return 'Poor'
        time_diff = self.release_time - self.dip_time
        if 0.0 < time_diff < 1.0:
            return 'Good'
        return 'Poor'

    def draw_overlay(self, frame: np.ndarray, lm: Sequence[Any]) -> None:
        """Draws pose skeleton, joints, and shot metrics onto the frame."""
        h, w = frame.shape[:2]

        for start_idx, end_idx in POSE_CONNECTIONS:
            p1, p2 = lm[start_idx], lm[end_idx]
            if p1.visibility > 0.5 and p2.visibility > 0.5:
                pt1 = (int(p1.x * w), int(p1.y * h))
                pt2 = (int(p2.x * w), int(p2.y * h))
                cv2.line(frame, pt1, pt2, (0, 255, 255), 2)

        for idx in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            p = lm[idx]
            if p.visibility > 0.5:
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 5, (0, 165, 255), -1)

        verdict_color = (255, 255, 255)
        if 'Good' in self.last_verdict:
            verdict_color = (0, 255, 0)
        elif 'Bad' in self.last_verdict:
            verdict_color = (0, 0, 255)

        chain_color = (255, 255, 255)
        if self.kinetic_chain_status == 'Good':
            chain_color = (0, 255, 0)
        elif self.kinetic_chain_status == 'Poor':
            chain_color = (0, 0, 255)

        dip_txt = f'{self.dip1:.1f}' if self.dip1 < 360.0 else '-'
        cv2.putText(frame, f'Verdict: {self.last_verdict}', (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, verdict_color, 2)
        cv2.putText(frame, f'Dip: {dip_txt} | Release: {self.release_angle1:.1f}', (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f'Kinetic Chain: {self.kinetic_chain_status}', (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, chain_color, 2)

    def publish_annotated(self, frame: np.ndarray, stamp: Any) -> None:
        """Publishes the annotated BGR frame as a ROS Image message."""
        out_img = Image()
        out_img.header.stamp = stamp
        out_img.height, out_img.width = frame.shape[:2]
        out_img.encoding = 'bgr8'
        out_img.is_bigendian = False
        out_img.step = out_img.width * 3
        out_img.data = frame.tobytes()
        self.annotated_pub.publish(out_img)

    def image_callback(self, msg: Image) -> None:
        """Processes incoming camera frames, tracks shot angles, and publishes features."""
        current_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3)).copy()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self.landmarker.detect(mp_image)

        if not results.pose_landmarks:
            if self.annotated_pub.get_subscription_count() > 0:
                self.publish_annotated(frame, msg.header.stamp)
            return

        lm = results.pose_landmarks[0]
        bp = {
            'l_hip': lm[23], 'r_hip': lm[24],
            'l_knee': lm[25], 'r_knee': lm[26],
            'l_ankle': lm[27], 'r_ankle': lm[28],
            'l_shoulder': lm[11], 'r_shoulder': lm[12],
            'l_elbow': lm[13], 'r_elbow': lm[14],
            'l_wrist': lm[15], 'r_wrist': lm[16],
        }

        # Calculate knee and elbow joint angles
        deg1, _ = calculate_angle(bp['l_hip'], bp['l_knee'], bp['l_ankle'])
        deg3, _ = calculate_angle(bp['r_hip'], bp['r_knee'], bp['r_ankle'])
        deg2, _ = calculate_angle(bp['r_shoulder'], bp['r_elbow'], bp['r_wrist'])
        deg4, _ = calculate_angle(bp['l_shoulder'], bp['l_elbow'], bp['l_wrist'])

        # Track minimum knee dip and maximum elbow release angle
        current_dip: Optional[float] = None
        if deg1 is not None and deg3 is not None:
            current_dip = min(deg1, deg3)
        elif deg1 is not None:
            current_dip = deg1
        elif deg3 is not None:
            current_dip = deg3

        # Reset displayed status when wrists drop below hips
        hands_down = bp['r_wrist'].y > bp['r_hip'].y or bp['l_wrist'].y > bp['l_hip'].y
        if hands_down:
            self.last_verdict = 'Waiting...'
            self.kinetic_chain_status = 'Waiting...'

        hands_up = bp['r_wrist'].y < bp['r_hip'].y or bp['l_wrist'].y < bp['l_hip'].y
        if current_dip is not None and current_dip < self.dip1 and hands_up:
            self.dip_time = current_time
            self.dip1 = current_dip

        deg_temp = deg2 if bp['r_wrist'].y < bp['l_wrist'].y else deg4
        if deg_temp is not None and deg_temp > self.release_angle1:
            self.release_angle1 = deg_temp
            self.release_time = current_time
            if self.dip_time > 0.0:
                self.kinetic_chain_status = self.evaluate_kinetic_chain()

        # Publish extracted features once shot follow-through completes
        if (
            self.release_time != 0.0
            and (current_time - self.release_time >= 1.0)
            and (deg_temp is not None and deg_temp < 90.0)
        ):
            self.kinetic_chain_status = self.evaluate_kinetic_chain()

            out_msg = Float32MultiArray()
            out_msg.data = [float(self.dip1), float(self.release_angle1)]
            self.features_pub.publish(out_msg)

            self.get_logger().info(
                f'Shot detected -> dip: {self.dip1:.1f}, release: {self.release_angle1:.1f}, '
                f'kinetic_chain: {self.kinetic_chain_status}'
            )

            self.dip1 = 360.0
            self.release_angle1 = 0.0
            self.dip_time = 0.0
            self.release_time = 0.0

        if self.annotated_pub.get_subscription_count() > 0:
            self.draw_overlay(frame, lm)
            self.publish_annotated(frame, msg.header.stamp)

    def destroy_node(self) -> None:
        """Releases the MediaPipe landmarker and destroys the node."""
        self.landmarker.close()
        super().destroy_node()

def main(args: Optional[List[str]] = None) -> None:
    """Entry point for the pose estimator node."""
    rclpy.init(args=args)
    node = PoseEstimatorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
