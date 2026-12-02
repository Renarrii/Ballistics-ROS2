from typing import List, Optional
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

class VideoSourceNode(Node):
    """ROS 2 node streaming video file frames to a camera topic."""

    def __init__(self) -> None:
        """Opens the video source and starts the frame publishing timer."""
        super().__init__('video_source_node')
        self.declare_parameter('video_path', '/ros2_ws/shot_video.mp4')
        self.declare_parameter('fps', 0.0)

        video_path = self.get_parameter('video_path').get_parameter_value().string_value
        fps_param = self.get_parameter('fps').get_parameter_value().double_value

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            self.get_logger().error(f'Cannot open video: {video_path}')
            raise RuntimeError(f'Cannot open video: {video_path}')

        fps = fps_param if fps_param > 0.0 else self.cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0.0:
            fps = 30.0

        self.publisher_ = self.create_publisher(Image, '/camera/image_raw', 10)
        self.timer = self.create_timer(1.0 / fps, self.timer_callback)
        self.get_logger().info(f'Starting video: {video_path} ({fps:.1f} FPS)')

    def timer_callback(self) -> None:
        """Reads the next frame (looping on EOF) and publishes it as a ROS Image."""
        success, frame = self.cap.read()
        if not success:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return

        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.height, msg.width = frame.shape[:2]
        msg.encoding = 'bgr8'
        msg.is_bigendian = False
        msg.step = msg.width * 3
        msg.data = frame.tobytes()
        self.publisher_.publish(msg)

    def destroy_node(self) -> None:
        """Releases the video capture device and destroys the node."""
        if self.cap.isOpened():
            self.cap.release()
        super().destroy_node()

def main(args: Optional[List[str]] = None) -> None:
    """Entry point for the video source node."""
    rclpy.init(args=args)
    node = VideoSourceNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
