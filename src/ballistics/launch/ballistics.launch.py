from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description() -> LaunchDescription:
    """Generates the ROS 2 launch description for the ballistics pipeline."""
    return LaunchDescription([
        DeclareLaunchArgument('video_path', default_value='/ros2_ws/dame.mp4'),
        DeclareLaunchArgument('model_path', default_value='/ros2_ws/model.pkl'),
        DeclareLaunchArgument('gather_data', default_value='false'),
        DeclareLaunchArgument('is_good_shot', default_value='true'),
        DeclareLaunchArgument('dataset_path', default_value='/ros2_ws/dataset.csv'),
        Node(
            package='ballistics',
            executable='video_source',
            name='video_source_node',
            output='screen',
            parameters=[{
                'video_path': LaunchConfiguration('video_path'),
                'fps': 0.0,
            }],
        ),
        Node(
            package='ballistics',
            executable='pose_estimator',
            name='pose_estimator_node',
            output='screen',
        ),
        Node(
            package='ballistics',
            executable='shot_classifier',
            name='shot_classifier_node',
            output='screen',
            parameters=[{
                'model_path': LaunchConfiguration('model_path'),
                'gather_data': ParameterValue(LaunchConfiguration('gather_data'), value_type=bool),
                'is_good_shot': ParameterValue(LaunchConfiguration('is_good_shot'), value_type=bool),
                'dataset_path': LaunchConfiguration('dataset_path'),
            }],
        ),
        Node(
            package='ballistics',
            executable='web_viewer',
            name='web_viewer_node',
            output='screen',
            parameters=[{'port': 8080}],
        ),
    ])
