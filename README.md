# mujoco-arm-kinematics

C++ forward kinematics and inverse-kinematics pick-and-place demo for a 5-joint arm in MuJoCo.

- `fk_viewer.cpp`: forward kinematics checked against MuJoCo, with a viewer.
- `pick_place.cpp`: damped-least-squares IK and a kinematic pick-and-place demo.
- `pick_place_scene.xml`: scene that includes the arm's `main.xml` and adds a cube.

The arm model comes from https://github.com/felixokolo/MuJoCo_tutorials (folder 5).
Put `pick_place_scene.xml` next to that `main.xml`.

## Build
cmake -B build -DMUJOCO_DIR=/path/to/mujoco-4.0.1
cmake --build build

## Run
./build/fk_viewer /path/to/main.xml
./build/pick_place /path/to/pick_place_scene.xml