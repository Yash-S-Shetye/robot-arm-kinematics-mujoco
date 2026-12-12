# mujoco-arm-kinematics

C++ examples for a 5-joint robotic arm in [MuJoCo](https://github.com/google-deepmind/mujoco):

| Program | What it does |
|---|---|
| `fk_viewer` | Computes forward kinematics from the model's joint axes and link offsets, checks it against MuJoCo's own result, and animates the arm. |
| `pick_place` | Damped-least-squares inverse kinematics plus a pick-and-place demo with a cube, using a collision check against the base/table. |

The arm model comes from the tutorial repo
[felixokolo/MuJoCo_tutorials](https://github.com/felixokolo/MuJoCo_tutorials) (folder `5`).
That model is **not** included here; download it separately.

## Repository layout

```
fk_viewer.cpp            forward kinematics + viewer
pick_place.cpp           inverse kinematics + pick-and-place demo
pick_place_scene.xml     scene: includes the arm's main.xml and adds a cube
CMakeLists.txt           builds both programs
```

## Requirements

- Linux (tested on Ubuntu; x86_64 or aarch64)
- A C++17 compiler, CMake 3.18 or newer, and GLFW
- MuJoCo **3.2 or newer** (needed for the `<attach>` element the arm model uses).
  The code is written for **MuJoCo 4.x**. On 3.x, the two `mjv_moveCamera(...)` calls need an extra `&scn`
  argument before `&cam`.

```bash
sudo apt install build-essential cmake libglfw3-dev libgl1-mesa-dev
```

## Setup

### 1. Install MuJoCo

Download the Linux tarball that matches your CPU (`uname -m`) from the
[MuJoCo releases page](https://github.com/google-deepmind/mujoco/releases) and extract it:

```bash
mkdir -p ~/.mujoco
tar -xzf ~/Downloads/mujoco-4.0.1-linux-x86_64.tar.gz -C ~/.mujoco
ls ~/.mujoco/mujoco-4.0.1        # should contain bin/ include/ lib/
```

Use the file name of the version you downloaded. If you later see `Exec format error`, you downloaded the
wrong architecture.

### 2. Get the arm model

```bash
git clone https://github.com/felixokolo/MuJoCo_tutorials.git
ls MuJoCo_tutorials/5            # contains main.xml and models/
```

### 3. Put the scene file next to the arm

`pick_place_scene.xml` includes `main.xml`, so the two must be in the **same folder**:

```bash
cp pick_place_scene.xml MuJoCo_tutorials/5/
```

### 4. Check that MuJoCo works (optional but recommended)

```bash
~/.mujoco/mujoco-4.0.1/bin/simulate MuJoCo_tutorials/5/main.xml
```

If the arm appears, the install, OpenGL and the model files are all fine. The viewer binary may have a different
name in your package (MuJoCo 4 also ships a Studio viewer), so check `ls bin`.

## Build

```bash
cmake -B build -DMUJOCO_DIR=$HOME/.mujoco/mujoco-4.0.1
cmake --build build
```

`MUJOCO_DIR` is the folder that contains `include/` and `lib/`. This produces `build/fk_viewer` and
`build/pick_place`.

## Run the forward kinematics viewer (`fk_viewer`)

```bash
./build/fk_viewer path/to/MuJoCo_tutorials/5/main.xml gripper_Gripper
```

Arguments:

```
fk_viewer model.xml [end_effector_body_or_site] [--dynamic]
```

- `end_effector_body_or_site`: the body (or site) whose pose is computed. If omitted, the last body in the model is
  used. For this arm, use `gripper_Gripper`. If the name doesn't exist, the program lists all body names.
- `--dynamic`: drive the arm's position actuators and step the physics, instead of setting joint angles directly.
  The arm may sag under gravity because the actuator gains are low.

What you should see:

- The arm sweeping through its joint ranges on its own.
- A **red sphere** that stays attached to the end-effector. It is drawn at the position computed by the program's
  own forward kinematics.
- In the terminal, once per second:
  `EE pos (ours): [...]   |error vs MuJoCo| = 1.2e-16`. The error should be around 1e-15 or smaller.

At startup it also prints every body and site in the model, which helps when choosing an end-effector name.

## Run the pick-and-place demo (`pick_place`)

```bash
./build/pick_place path/to/MuJoCo_tutorials/5/pick_place_scene.xml
```

With no options it uses sensible defaults for this arm: it detects the top of the base/table, rests a cube on it,
finds the gripper's fingertips, and approaches from above.

What you should see:

- The arm moves to a red cube, "grasps" it, carries it to a second spot on the table, releases it, and returns home.
  The motion repeats in a loop.
- A **red dot** at the grasp point, a **green dot** at the pick location, a **blue dot** at the place location.
- A text overlay with the current phase (move above pick, descend, grasp, lift, transfer, descend to place, release,
  retreat, return home).
- In the terminal: the detected table height, the gripper geometry extents, the automatically chosen grasp point,
  the worst IK tracking error, and a per-phase clearance report between the arm and the base/table.

### Options

```
pick_place scene.xml [options]

  --ee NAME            end-effector body                      (default: gripper_Gripper)
  --pick X Y Z         where the cube starts, world frame     (default: 0.20 0.10, on the table)
  --place X Y Z        where the cube goes, world frame       (default: 0.18 -0.12, on the table)
  --hover H            hover height above targets, metres     (default: 0.10)
  --table-z Z          height of the surface the cube rests on (default: auto-detected)
  --tool-axis A        axis the fingers point along:
                       x | -x | y | -y | z | -z               (default: -x)
  --tcp X Y Z          grasp point in the end-effector frame  (default: automatic)
  --grasp-depth D      how far the fingertips extend past the grasp point
                       (default: cube half-size minus 5 mm)
  --no-down            do not point the tool axis straight down (position-only IK)
  --no-align           do not rotate the cube to match the gripper's closing axis
  --no-check           skip the arm-vs-base/table collision check
```

Examples:

```bash
# Different pick and place positions (metres, world frame; the arm's reach is only about 0.5 m)
./build/pick_place MuJoCo_tutorials/5/pick_place_scene.xml --pick 0.22 0.08 -1 --place 0.15 -0.15 -1

# Set the table height yourself if auto-detection picked the wrong geometry
./build/pick_place MuJoCo_tutorials/5/pick_place_scene.xml --table-z 0.08
```

A negative `Z` in `--pick` / `--place` means "rest the cube on the table".

### Mouse controls (both programs)

- Left-drag: rotate. Right-drag: pan. Scroll: zoom. Hold Shift while dragging to rotate or pan horizontally.

## How the pick-and-place demo works

1. **Inverse kinematics.** Damped least squares on MuJoCo's Jacobian (`mj_jac`) finds joint angles that put the
   grasp point at a target and, optionally, point the tool axis straight down. Random restarts pick a solution
   close to the current pose.
2. **Collision check.** `mj_geomDistance` measures the distance between every moving link and every static geom
   (base, table). Solutions that penetrate are rejected, and the trajectory is checked and reported per phase.
3. **Trajectory.** The whole motion is solved up front, then played back in real time.
4. **Grasp.** The model's gripper has no actuator in `main.xml`, so the grasp is kinematic: the cube is rigidly
   attached to the end-effector between grasp and release. No physics runs in this mode.

## Troubleshooting

| Problem | What to try |
|---|---|
| `Exec format error` when running a MuJoCo binary | Wrong CPU architecture or OS. Check `uname -m` and re-download the matching tarball. |
| CMake: `MUJOCO_LIB` not found | Pass `-DMUJOCO_DIR=...` pointing at the folder with `include/` and `lib/`; delete `build/` and retry. |
| `mjv_moveCamera` argument error at build time | You are building against MuJoCo 3.x; add `&scn` before `&cam` in both calls, or use MuJoCo 4.x. |
| Load error mentioning a missing file | `main.xml` must stay next to its `models/` folder, and `pick_place_scene.xml` must be in the same folder as `main.xml`. |
| Window doesn't open, or OpenGL/GLFW errors | Install `libglfw3-dev libgl1-mesa-dev`. Over SSH or in a VM you need a display and OpenGL support. |
| `IK failed ... not reachable` | The target is outside the arm's workspace. Move `--pick` / `--place` closer to the base, or try `--no-down`. |
| `Every IK solution ... collides with the base/table` | Move the target away from the base, adjust `--grasp-depth` or `--tcp`, or use `--no-check` to ignore collisions. |
| Arm reaches with the wrong part of the gripper | Check the printed "Gripper geometry extent". Try the opposite `--tool-axis`. |
| Cube floats or sits inside the base | Read the printed "Static geoms" list and set `--table-z` to the correct surface height. |

## Limitations

- The grasp is simulated by attaching the cube to the gripper; the gripper fingers do not close.
- The collision check uses convex hulls of the meshes, does not check the arm against itself, and samples the path
  every few frames.
- The arm has 5 joints, so it can reach a position plus a pointing direction, but not an arbitrary 6-D pose.