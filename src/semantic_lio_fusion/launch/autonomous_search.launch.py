import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


WORKTREE_ROOT = os.environ.get("WORKTREE_ROOT", "/mnt/zhuanyi/WMNavigation_Worktree")


def _declare(name, default):
    return DeclareLaunchArgument(name, default_value=str(default))


def generate_launch_description():
    args = [
        ("use_sim_time", "true"),
        ("config", f"{WORKTREE_ROOT}/src/semantic_lio_fusion/config/autonomous_search.yaml"),
        ("instruction", ""),
        ("goal", "printer"),
        ("wait_for_runtime_instruction", "true"),
        ("execute", "true"),
        ("wait_for_result", "true"),
        ("verify_after_object_navigation", "true"),
        ("rate_hz", "0.2"),
        ("nav2_timeout_sec", "120.0"),
        ("nav2_action_name", "navigate_to_pose"),
        ("occupancy_topic", "/semantic_lio_fusion/lio_occupancy_grid"),
        ("odom_topic", "/smart_car/odom"),
        ("marker_topic", "/semantic_lio_fusion/object_markers"),
        ("semantic_json_topic", "/semantic_lio_fusion/semantic_objects"),
        ("rgb_topic", "/smart_car/depth_camera/rgb/image_raw"),
        ("decision_topic", "/semantic_lio_fusion/search_decision"),
        ("status_topic", "/semantic_lio_fusion/search_status"),
        ("search_markers_topic", "/semantic_lio_fusion/search_markers"),
        ("task_plan_topic", "/semantic_lio_fusion/task_plan"),
        ("qqbot_instruction_topic", "/semantic_lio_fusion/qqbot_instruction"),
        ("use_marker_semantics", "false"),
        ("reasoner_type", ""),
        ("verification_type", "vlm"),
        ("llm_env_file", ""),
        ("vlm_env_file", ""),
        ("llm_model", ""),
        ("vlm_model", ""),
        ("api_base", ""),
        ("task_max_navigation_failures", "6"),
        ("task_max_verification_failures", "4"),
        ("task_max_total_ticks", "0"),
        ("task_max_runtime_sec", "0.0"),
        ("use_btgen", "true"),
        ("btgen_import_path", f"{WORKTREE_ROOT}/src/WMNavigation/ambiguous_bt_planner"),
        ("btgen_generator", "auto"),
        ("btgen_max_tokens", "1800"),
        ("btgen_temperature", "0.0"),
        ("btgen_include_runtime_context", "true"),
        ("btgen_allow_local_fallback", "true"),
        ("virtual_skill_mode", "virtual_success"),
        ("btgen_allow_replan", "true"),
        ("btgen_max_replans", "2"),
        ("log_enabled", "true"),
        ("log_dir", f"{WORKTREE_ROOT}/workspaces/gazebo_office_validation/autonomous_search_logs/latest"),
        ("auto_patrol_enabled", "true"),
        ("auto_patrol_require_world_model_verified", "true"),
        ("auto_patrol_require_search_execution", "true"),
        ("auto_patrol_route", f"{WORKTREE_ROOT}/workspaces/gazebo_office_validation/planning/office_patrol_route_nav2_executable.yaml"),
        ("auto_patrol_mode", "auto"),
        ("auto_patrol_cmd_vel_topic", "/smart_car/cmd_vel"),
        ("auto_patrol_odom_topic", "/smart_car/odom"),
        ("auto_patrol_status_topic", "/semantic_map/patrol_execution_status"),
        ("auto_patrol_active_goal_topic", "/semantic_map/active_patrol_goal"),
        ("auto_patrol_goal_timeout", "160.0"),
        ("auto_patrol_goal_tolerance", "0.55"),
        ("auto_patrol_yaw_tolerance", "0.25"),
        ("auto_patrol_dwell_scale", "1.0"),
        ("auto_patrol_linear_speed", "0.30"),
        ("auto_patrol_angular_speed", "0.80"),
        ("auto_patrol_control_rate", "20.0"),
        ("auto_patrol_start_index", "0"),
        ("auto_patrol_max_goals", "0"),
        ("auto_patrol_avoid_duplicate_executor", "true"),
        ("auto_patrol_stop_on_new_task", "true"),
        ("auto_patrol_stop_on_shutdown", "true"),
        ("auto_patrol_log_dir", f"{WORKTREE_ROOT}/workspaces/gazebo_office_validation/autonomous_search_logs/latest/auto_patrol"),
    ]
    parameters = {name: LaunchConfiguration(name) for name, _default in args}

    return LaunchDescription(
        [_declare(name, default) for name, default in args]
        + [
            Node(
                package="semantic_lio_fusion",
                executable="autonomous_search_node.py",
                name="semantic_lio_fusion_autonomous_search",
                output="screen",
                parameters=[parameters],
            )
        ]
    )
