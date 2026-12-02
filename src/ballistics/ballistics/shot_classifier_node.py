import csv
import os
from typing import Any, List, Optional
import joblib
import pandas as pd
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String


class ShotClassifierNode(Node):
    """ROS 2 node classifying basketball shots or recording samples to a CSV dataset."""

    def __init__(self) -> None:
        """Initializes inference or data gathering mode and ROS 2 interfaces."""
        super().__init__('shot_classifier_node')
        self.declare_parameter('model_path', '/ros2_ws/model.pkl')
        self.declare_parameter('gather_data', False)
        self.declare_parameter('is_good_shot', True)
        self.declare_parameter('dataset_path', '/ros2_ws/dataset.csv')

        self.gather_data: bool = self.get_parameter('gather_data').get_parameter_value().bool_value
        self.is_good_shot: bool = self.get_parameter('is_good_shot').get_parameter_value().bool_value
        self.dataset_path: str = self.get_parameter('dataset_path').get_parameter_value().string_value
        self.model: Any = None

        if self.gather_data:
            self.get_logger().info(
                f'Data gathering enabled -> {self.dataset_path} (is_good={int(self.is_good_shot)})'
            )
        else:
            model_path = self.get_parameter('model_path').get_parameter_value().string_value
            if not os.path.isfile(model_path):
                self.get_logger().error(f'Model not found: {model_path}')
                raise FileNotFoundError(f'Model file not found: {model_path}')

            self.model = joblib.load(model_path)
            self.get_logger().info(f'Loaded ML model: {model_path}')

        self.subscription = self.create_subscription(
            Float32MultiArray, '/shot/features', self.features_callback, 10
        )
        self.verdict_pub = self.create_publisher(String, '/shot/verdict', 10)

    def _save_sample(self, dip: float, release: float) -> None:
        """Appends a labeled shot sample to the CSV dataset."""
        file_exists = os.path.isfile(self.dataset_path) and os.path.getsize(self.dataset_path) > 0
        parent_dir = os.path.dirname(self.dataset_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        label = int(self.is_good_shot)
        with open(self.dataset_path, mode='a', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists:
                writer.writerow(['dip', 'release', 'is_good'])
            writer.writerow([dip, release, label])

    def features_callback(self, msg: Float32MultiArray) -> None:
        """Records sample in gather mode or predicts shot quality and publishes the verdict."""
        if len(msg.data) < 2:
            self.get_logger().warn('Received incomplete feature data.')
            return

        dip, release = float(msg.data[0]), float(msg.data[1])

        if self.gather_data:
            self._save_sample(dip, release)
            verdict_text = 'Saved (Good)' if self.is_good_shot else 'Saved (Bad)'

            out_msg = String()
            out_msg.data = verdict_text
            self.verdict_pub.publish(out_msg)

            self.get_logger().info(
                f'Saved sample (dip={dip:.1f}, release={release:.1f}, is_good={int(self.is_good_shot)})'
            )
            return

        features = pd.DataFrame([[dip, release]], columns=['dip', 'release'])
        prediction = self.model.predict(features)[0]

        verdict_text = 'Good angles' if prediction == 1 else 'Bad angles'

        out_msg = String()
        out_msg.data = verdict_text
        self.verdict_pub.publish(out_msg)

        self.get_logger().info(
            f'Shot verdict (dip={dip:.1f}, release={release:.1f}): {verdict_text}'
        )


def main(args: Optional[List[str]] = None) -> None:
    """Entry point for the shot classifier node."""
    rclpy.init(args=args)
    node = ShotClassifierNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
