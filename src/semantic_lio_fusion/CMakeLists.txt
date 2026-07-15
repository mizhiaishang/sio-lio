cmake_minimum_required(VERSION 3.8)
project(semantic_lio_fusion)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS
  ros/scripts/execute_patrol_route.py
  ros/scripts/online_semantic_observer.py
  ros/scripts/mapping_semantic_planning_dashboard.py
  ros/scripts/bt_llm_feedback_dashboard.py
  ros/scripts/autonomous_search_node.py
  ros/scripts/openclaw_qqbot_instruction_bridge.py
  ros/scripts/scan_to_8line_cloud.py
  ros/scripts/lightweight_scan_mapper.py
  tools/gazebo_model_state_pose_bridge.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
