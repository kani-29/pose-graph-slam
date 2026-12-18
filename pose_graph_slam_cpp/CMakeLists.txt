cmake_minimum_required(VERSION 3.8)
project(pose_graph_slam_cpp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(Eigen3 REQUIRED)


include_directories(
  include
  ${EIGEN3_INCLUDE_DIRS}
)

add_library(pose_graph_slam_core
  src/registration/icp.cpp
  src/mapping/keyframe.cpp
  src/graph/pose_graph.cpp
  src/graph/loop_closure.cpp
  src/graph/optimizer.cpp
)

target_include_directories(pose_graph_slam_core PUBLIC
  include
  ${EIGEN3_INCLUDE_DIRS}
)

target_link_libraries(pose_graph_slam_core
  Eigen3::Eigen
)

add_executable(pose_graph_occupancy_grid_node src/occupancy_grid_node.cpp)
ament_target_dependencies(pose_graph_occupancy_grid_node
  rclcpp sensor_msgs nav_msgs geometry_msgs)
target_link_libraries(pose_graph_occupancy_grid_node pose_graph_slam_core)
install(TARGETS pose_graph_slam_core pose_graph_occupancy_grid_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY rviz/ DESTINATION share/${PROJECT_NAME}/rviz)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
