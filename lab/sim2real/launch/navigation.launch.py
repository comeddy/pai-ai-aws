"""ROS 2 launch file for the Isaac ROS navigation stack.

Starts three subsystems:
  1. Isaac ROS Visual SLAM  – visual odometry + mapping
  2. Isaac ROS Object Detection (TensorRT) – obstacle / target detection
  3. Nav2  – planning, control, costmaps, behaviour-tree navigator
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetRemap
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    # ---- Declare arguments ---------------------------------------------------
    perception_engine_arg = DeclareLaunchArgument(
        "perception_engine",
        default_value="/opt/models/perception_fp16.engine",
        description="Path to the TensorRT perception engine",
    )
    navigation_engine_arg = DeclareLaunchArgument(
        "navigation_engine",
        default_value="/opt/models/navigation_fp16.engine",
        description="Path to the TensorRT navigation engine",
    )
    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value="/opt/config/navigation_params.yaml",
        description="Path to Nav2 parameter YAML file",
    )
    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="false",
        description="Use simulation clock if true",
    )
    enable_slam_arg = DeclareLaunchArgument(
        "enable_slam",
        default_value="true",
        description="Enable Isaac ROS Visual SLAM",
    )

    # ---- Substitutions -------------------------------------------------------
    perception_engine = LaunchConfiguration("perception_engine")
    navigation_engine = LaunchConfiguration("navigation_engine")
    params_file = LaunchConfiguration("params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")
    enable_slam = LaunchConfiguration("enable_slam")

    # =========================================================================
    # 1. Isaac ROS Visual SLAM
    # =========================================================================
    visual_slam_node = Node(
        package="isaac_ros_visual_slam",
        executable="visual_slam_node",
        name="visual_slam",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "denoise_input_images": True,
                "rectified_images": True,
                "enable_imu_fusion": True,
                "gyro_noise_density": 0.000244,
                "gyro_random_walk": 0.000019393,
                "accel_noise_density": 0.001862,
                "accel_random_walk": 0.003,
                "calibration_frequency": 200.0,
                "img_jitter_threshold_ms": 34.0,
                "enable_localization_n_mapping": True,
                "enable_observations": True,
            }
        ],
        remappings=[
            ("stereo_camera/left/image", "/camera/left/image_raw"),
            ("stereo_camera/left/camera_info", "/camera/left/camera_info"),
            ("stereo_camera/right/image", "/camera/right/image_raw"),
            ("stereo_camera/right/camera_info", "/camera/right/camera_info"),
            ("visual_slam/imu", "/imu/data"),
        ],
        condition=IfCondition(enable_slam),
    )

    # =========================================================================
    # 2. Isaac ROS Object Detection (TensorRT)
    # =========================================================================
    # Encoder: resize + normalise camera images
    encoder_node = Node(
        package="isaac_ros_dnn_image_encoder",
        executable="dnn_image_encoder",
        name="dnn_image_encoder",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "input_image_width": 640,
                "input_image_height": 480,
                "network_image_width": 640,
                "network_image_height": 640,
                "image_mean": [0.485, 0.456, 0.406],
                "image_stddev": [0.229, 0.224, 0.225],
            }
        ],
        remappings=[
            ("image", "/camera/left/image_raw"),
            ("camera_info", "/camera/left/camera_info"),
        ],
    )

    # TensorRT inference node
    tensorrt_node = Node(
        package="isaac_ros_tensor_rt",
        executable="isaac_ros_tensor_rt",
        name="tensor_rt_inference",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "model_file_path": perception_engine,
                "engine_file_path": perception_engine,
                "input_tensor_names": ["input_tensor"],
                "input_binding_names": ["images"],
                "output_tensor_names": ["output_tensor"],
                "output_binding_names": ["output0"],
                "verbose": False,
                "force_engine_update": False,
            }
        ],
    )

    # Detection decoder (YOLO-style post-processing)
    detection_decoder_node = Node(
        package="isaac_ros_detectnet",
        executable="detectnet_decoder_node",
        name="detectnet_decoder",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "label_list": [
                    "person",
                    "forklift",
                    "pallet",
                    "shelf",
                    "obstacle",
                ],
                "confidence_threshold": 0.35,
                "nms_threshold": 0.45,
            }
        ],
    )

    object_detection_group = GroupAction(
        actions=[
            encoder_node,
            tensorrt_node,
            detection_decoder_node,
        ]
    )

    # =========================================================================
    # 3. Nav2 Navigation Stack
    # =========================================================================
    nav2_bringup_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("nav2_bringup"), "launch", "navigation_launch.py"]
            )
        ),
        launch_arguments={
            "use_sim_time": use_sim_time,
            "params_file": params_file,
            "autostart": "true",
        }.items(),
    )

    # =========================================================================
    # 4. Lifecycle manager — bring everything up in order
    # =========================================================================
    lifecycle_manager_node = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_navigation",
        output="screen",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "autostart": True,
                "node_names": [
                    "controller_server",
                    "planner_server",
                    "bt_navigator",
                    "waypoint_follower",
                    "velocity_smoother",
                ],
            }
        ],
    )

    # =========================================================================
    # Assemble launch description
    # =========================================================================
    return LaunchDescription(
        [
            # Arguments
            perception_engine_arg,
            navigation_engine_arg,
            params_file_arg,
            use_sim_time_arg,
            enable_slam_arg,
            # Nodes / groups
            visual_slam_node,
            object_detection_group,
            nav2_bringup_launch,
            lifecycle_manager_node,
        ]
    )
