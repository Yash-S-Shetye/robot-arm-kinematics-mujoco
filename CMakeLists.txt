cmake_minimum_required(VERSION 3.18)
project(fk_viewer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Point this at the extracted MuJoCo release, e.g. -DMUJOCO_DIR=$HOME/mujoco-3.x.x
set(MUJOCO_DIR "" CACHE PATH "Path to the extracted MuJoCo release (contains include/ and lib/)")

find_package(glfw3 REQUIRED)
find_library(MUJOCO_LIB mujoco PATHS ${MUJOCO_DIR}/lib NO_DEFAULT_PATH REQUIRED)

add_executable(fk_viewer fk_viewer.cpp)
target_include_directories(fk_viewer PRIVATE ${MUJOCO_DIR}/include)
target_link_libraries(fk_viewer PRIVATE ${MUJOCO_LIB} glfw)
set_target_properties(fk_viewer PROPERTIES BUILD_RPATH ${MUJOCO_DIR}/lib)

add_executable(pick_place pick_place.cpp)
target_include_directories(pick_place PRIVATE ${MUJOCO_DIR}/include)
target_link_libraries(pick_place PRIVATE ${MUJOCO_LIB} glfw)
set_target_properties(pick_place PROPERTIES BUILD_RPATH ${MUJOCO_DIR}/lib)