cmake_minimum_required(VERSION 3.14)
project(navlab_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Core robotics library (framework-independent C++17)
add_library(navlab_core
  src/sim_core.cpp
  src/controller_core.cpp
)
target_include_directories(navlab_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

# Standalone C++17 unit test executable (runs in both standalone CMake and ROS 2 colcon)
enable_testing()
add_executable(test_navlab_core test/test_navlab_core.cpp)
target_link_libraries(test_navlab_core PRIVATE navlab_core)
add_test(NAME test_navlab_core COMMAND test_navlab_core)

# Optional ROS 2 integration when ament_cmake is available
find_package(ament_cmake QUIET)
if(ament_cmake_FOUND)
  find_package(rclcpp REQUIRED)
  find_package(geometry_msgs REQUIRED)
  find_package(nav_msgs REQUIRED)
  find_package(sensor_msgs REQUIRED)

  add_executable(sim_node src/sim_node.cpp)
  target_link_libraries(sim_node PRIVATE navlab_core)
  ament_target_dependencies(sim_node rclcpp geometry_msgs nav_msgs sensor_msgs)

  add_executable(controller_node src/controller_node.cpp)
  target_link_libraries(controller_node PRIVATE navlab_core)
  ament_target_dependencies(controller_node rclcpp geometry_msgs sensor_msgs)

  install(TARGETS navlab_core sim_node controller_node
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION lib/${PROJECT_NAME}
  )
  install(DIRECTORY include/
    DESTINATION include
  )

  ament_package()
endif()
