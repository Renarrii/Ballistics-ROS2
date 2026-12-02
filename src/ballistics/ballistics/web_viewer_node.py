import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, List, Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class WebViewerNode(Node):
    """ROS 2 node serving annotated camera frames over an MJPEG HTTP stream."""

    def __init__(self) -> None:
        """Starts the MJPEG HTTP server and subscribes to annotated frames."""
        super().__init__('web_viewer_node')

        self.declare_parameter('port', 8080)
        port = self.get_parameter('port').get_parameter_value().integer_value

        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None

        self.subscription = self.create_subscription(
            Image, '/pose/image_annotated', self.image_callback, 10
        )

        node_ref = self

        class StreamHandler(BaseHTTPRequestHandler):
            """HTTP handler serving a continuous MJPEG stream."""

            def do_GET(self) -> None:
                """Streams the latest JPEG frames as an MJPEG HTTP response."""
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                try:
                    while True:
                        with node_ref._lock:
                            jpg = node_ref._latest_jpeg
                        if jpg is not None:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n')
                            self.wfile.write(jpg)
                            self.wfile.write(b'\r\n')
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, format: str, *args: Any) -> None:
                pass  # Suppress default HTTP request logs

        self.server = ThreadingHTTPServer(('0.0.0.0', port), StreamHandler)
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        self.get_logger().info(f'Video stream active at: http://localhost:{port}')

    def image_callback(self, msg: Image) -> None:
        """Encodes incoming annotated frames to JPEG for streaming."""
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with self._lock:
                self._latest_jpeg = buf.tobytes()

    def destroy_node(self) -> None:
        """Shuts down the HTTP server and destroys the node."""
        self.server.shutdown()
        super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    """Entry point for the web viewer node."""
    rclpy.init(args=args)
    node = WebViewerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
