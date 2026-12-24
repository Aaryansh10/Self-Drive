cmake_minimum_required(VERSION 3.8)
project(parking_cpp)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(parking_interfaces REQUIRED)

set(DEPS rclcpp rclcpp_action tf2 tf2_ros geometry_msgs nav_msgs nav2_msgs std_msgs parking_interfaces)

add_library(parking_base STATIC src/server_base.cpp)
target_include_directories(parking_base PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
set_target_properties(parking_base PROPERTIES POSITION_INDEPENDENT_CODE ON)
ament_target_dependencies(parking_base ${DEPS})

foreach(exe pull_in_server pull_out_server parallel_server)
  add_executable(${exe} src/${exe}.cpp)
  target_link_libraries(${exe} parking_base)
  ament_target_dependencies(${exe} ${DEPS})
  install(TARGETS ${exe} DESTINATION lib/${PROJECT_NAME})
endforeach()

# ROS-free planner self-test:  ros2 run parking_cpp test_planners
add_executable(test_planners test/test_planners.cpp)
target_include_directories(test_planners PRIVATE include)
install(TARGETS test_planners DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY config launch trees DESTINATION share/${PROJECT_NAME})
ament_package()
