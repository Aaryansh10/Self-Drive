cmake_minimum_required(VERSION 3.8)
project(lane_change)
set(CMAKE_CXX_STANDARD 17)
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra)
endif()
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(mapping_cpp REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(lane_change_interfaces REQUIRED)
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)

add_executable(lane_change_server src/lane_change_server.cpp)
target_include_directories(lane_change_server PRIVATE include)
ament_target_dependencies(lane_change_server rclcpp rclcpp_action std_msgs std_srvs nav2_msgs nav_msgs geometry_msgs lane_change_interfaces tf2 tf2_ros tf2_geometry_msgs)

add_executable(lane_path_mux src/lane_path_mux.cpp)
ament_target_dependencies(lane_path_mux rclcpp rclcpp_action mapping_cpp nav2_msgs
  nav_msgs
  geometry_msgs
  std_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
)

install(TARGETS lane_change_server lane_path_mux DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
ament_export_include_directories(include)
ament_export_dependencies(rclcpp nav_msgs geometry_msgs tf2 tf2_ros tf2_geometry_msgs)
if(BUILD_TESTING)
  enable_testing()
  add_executable(test_lane_geometry test/test_lane_geometry.cpp)
  target_include_directories(test_lane_geometry PRIVATE include)
  add_test(NAME lane_geometry COMMAND test_lane_geometry)
endif()
ament_package()