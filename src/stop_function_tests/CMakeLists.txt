cmake_minimum_required(VERSION 3.8)
project(stop_function_tests)
find_package(ament_cmake REQUIRED)
# Use the main branch's existing header implementations directly. No changes or
# duplicate forks of its lane-following/shared-state nodes are needed.
set(BT_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/../bt/include")
set(DEPS rclcpp rclcpp_action std_msgs fusion_interfaces vision_interfaces
    lane_change_interfaces intersection_interfaces_cpp stop_interfaces
    behaviortree_cpp behaviortree_ros2 sensor_msgs tf2_ros tf2_sensor_msgs)
foreach(dep IN LISTS DEPS)
  find_package(${dep} REQUIRED)
endforeach()
add_executable(stop_test_executor src/executor.cpp)
target_compile_features(stop_test_executor PRIVATE cxx_std_17)
target_include_directories(stop_test_executor PRIVATE include "${BT_HEADERS}")
ament_target_dependencies(stop_test_executor ${DEPS})
target_link_libraries(stop_test_executor behaviortree_ros2::behaviortree_ros2)
install(TARGETS stop_test_executor DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
ament_package()
