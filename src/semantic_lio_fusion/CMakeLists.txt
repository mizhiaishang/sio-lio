cmake_minimum_required(VERSION 3.0.2)
project(semantic_lio_fusion)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
  visualization_msgs
  cv_bridge
  message_filters
)

catkin_package()

catkin_install_python(PROGRAMS
  ros/scripts/execute_patrol_route.py
  ros/scripts/online_semantic_observer.py
  ros/scripts/mapping_semantic_planning_dashboard.py
  ros/scripts/bt_llm_feedback_dashboard.py
  ros/scripts/autonomous_search_node.py
  ros/scripts/openclaw_qqbot_instruction_bridge.py
  ros/scripts/scan_to_8line_cloud.py
  ros/scripts/lightweight_scan_mapper.py
  tools/gazebo_model_state_pose_bridge.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  launch
  config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
