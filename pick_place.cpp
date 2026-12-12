// pick_place.cpp
// Numerical inverse kinematics (damped least squares) + a pick-and-place demo for the
// 5-joint arm in main.xml, using MuJoCo's own Jacobians.
//
// Usage:
//   ./pick_place pick_place_scene.xml [options]
//     --ee NAME          end-effector body            (default: gripper_Gripper)
//     --tcp X Y Z        grasp point in the EE frame  (default: automatic, see below)
//     --pick X Y Z       where the cube starts, world (default: 0.20 0.10, resting on the table)
//     --place X Y Z      where the cube goes, world   (default: 0.18 -0.12, resting on the table)
//     --hover H          hover height above targets   (default: 0.10)
//     --table-z Z        height of the surface the cube rests on (default: auto-detected
//                        from the largest static geom, i.e. the base/table top)
//     --tool-axis A      EE-frame axis the fingers point along: x|-x|y|-y|z|-z
//                        (default: -x; in Gripper.xml the Gripper body is rotated 180 deg
//                        about z, so its fingers extend toward -x)
//     --no-down          do NOT point the tool axis straight down (position-only IK)
//     --grasp-depth D    how far the fingertips extend past the grasp point
//                        (default: cube half-size minus 5 mm, so the tips stop just above the table)
//     --no-align         do not rotate the cube to line up with the gripper's closing axis
//     --no-check         skip the arm-vs-base/table collision check
//
// How it works
//   1. IK: solve for the 5 joint angles that put the TCP at a target (position), optionally
//      also aiming the tool axis down. Damped least squares: dq = (J^T J + l^2 I)^-1 J^T e.
//   2. A whole trajectory (home -> above pick -> pick -> lift -> above place -> place ->
//      retreat -> home) is solved up front, then played back in real time.
//   3. The gripper has no actuator in main.xml, so "grasping" is simulated kinematically:
//      the cube is rigidly attached to the end-effector between grasp and release.
//      No physics (mj_step) is run.

#include <mujoco/mujoco.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const int NJ = 5;
static const char* JOINT_NAMES[NJ] = {"joint_hip", "joint_hindarm", "joint_forearm",
                                      "joint_wrist", "joint_hand"};
static const double DT = 0.01;  // trajectory time step (s)

// ----------------------------------------------------------------------------
// Arm description
// ----------------------------------------------------------------------------
struct Arm {
  const mjModel* m = nullptr;
  int qadr[NJ], dadr[NJ];
  double lo[NJ], hi[NJ];
  int ee = -1;                       // end-effector body id
  double tcp[3] = {0, 0, 0};         // grasp point, expressed in the EE body frame
  bool use_orient = true;            // also point the tool axis straight down?
  double tool_axis[3] = {-1, 0, 0};  // tool axis in EE frame (gripper_Gripper: fingers extend along -x)
  double w_orient = 0.3;             // weight of the orientation rows
};

static bool initArm(Arm& A, const mjModel* m, const char* ee_name) {
  A.m = m;
  for (int i = 0; i < NJ; i++) {
    int j = mj_name2id(m, mjOBJ_JOINT, JOINT_NAMES[i]);
    if (j < 0) { std::fprintf(stderr, "Joint '%s' not found in model.\n", JOINT_NAMES[i]); return false; }
    A.qadr[i] = m->jnt_qposadr[j];
    A.dadr[i] = m->jnt_dofadr[j];
    if (m->jnt_limited[j]) { A.lo[i] = m->jnt_range[2 * j]; A.hi[i] = m->jnt_range[2 * j + 1]; }
    else                   { A.lo[i] = -mjPI;               A.hi[i] = mjPI; }
  }
  A.ee = mj_name2id(m, mjOBJ_BODY, ee_name);
  if (A.ee < 0) {
    std::fprintf(stderr, "No body named '%s'. Bodies in model:\n", ee_name);
    for (int i = 0; i < (int)m->nbody; i++) {
      const char* n = mj_id2name(m, mjOBJ_BODY, i);
      std::fprintf(stderr, "  %2d: %s\n", i, n ? n : "(unnamed)");
    }
    return false;
  }
  return true;
}

static void setQ(const Arm& A, mjData* d, const double q[NJ]) {
  for (int i = 0; i < NJ; i++) d->qpos[A.qadr[i]] = q[i];
}

static void updateKin(const Arm& A, mjData* d) {
  mj_kinematics(A.m, d);
  mj_comPos(A.m, d);  // needed by mj_jac
}

// TCP (grasp point) position in world coordinates; requires updateKin()
static void tcpWorld(const Arm& A, const mjData* d, double out[3]) {
  const double* p = d->xpos + 3 * A.ee;
  const double* R = d->xmat + 9 * A.ee;  // row-major 3x3
  for (int i = 0; i < 3; i++)
    out[i] = p[i] + R[3 * i] * A.tcp[0] + R[3 * i + 1] * A.tcp[1] + R[3 * i + 2] * A.tcp[2];
}

// Tool axis expressed in world coordinates
static void toolAxisWorld(const Arm& A, const mjData* d, double a[3]) {
  const double* R = d->xmat + 9 * A.ee;
  for (int i = 0; i < 3; i++)
    a[i] = R[3 * i] * A.tool_axis[0] + R[3 * i + 1] * A.tool_axis[1] + R[3 * i + 2] * A.tool_axis[2];
}

// ----------------------------------------------------------------------------
// Collision check: arm links vs static geometry (base, table, ...).
// Uses mj_geomDistance, so it works regardless of the model's contype/conaffinity settings.
// Pairs that already touch at the home pose (e.g. the first link sitting on the base)
// are ignored, since that contact is by design.
// ----------------------------------------------------------------------------
struct Collider {
  std::vector<int> moving, stat;
  std::vector<char> skip;     // [i * stat.size() + j]
  double margin = 0.002;      // penetration (m) tolerated before a pose counts as colliding
  bool enabled = false;
};

static void buildCollider(Collider& C, const Arm& A, mjData* d, const double q_home[NJ],
                          int cube_body) {
  const mjModel* m = A.m;
  for (int g = 0; g < (int)m->ngeom; g++) {
    if (m->geom_type[g] == mjGEOM_PLANE) continue;
    int b = m->geom_bodyid[g];
    if (b == cube_body) continue;
    if (m->body_weldid[b] == 0) C.stat.push_back(g); else C.moving.push_back(g);
  }
  C.skip.assign(C.moving.size() * C.stat.size(), 0);
  setQ(A, d, q_home);
  mj_kinematics(m, d);
  for (size_t i = 0; i < C.moving.size(); i++)
    for (size_t j = 0; j < C.stat.size(); j++) {
      double ft[6];
      if (mj_geomDistance(m, d, C.moving[i], C.stat[j], 0.05, ft) < 0.004)
        C.skip[i * C.stat.size() + j] = 1;
    }
  C.enabled = !C.moving.empty() && !C.stat.empty();
}

// Smallest signed distance (m) between any moving geom and any static geom (negative =
// penetration). Optionally returns the offending geom ids.
static double clearance(const Collider& C, const Arm& A, mjData* d, const double q[NJ],
                        int* gm_out = nullptr, int* gs_out = nullptr) {
  setQ(A, d, q);
  mj_kinematics(A.m, d);
  double best = 1.0;
  for (size_t i = 0; i < C.moving.size(); i++)
    for (size_t j = 0; j < C.stat.size(); j++) {
      if (C.skip[i * C.stat.size() + j]) continue;
      double ft[6];
      double dist = mj_geomDistance(A.m, d, C.moving[i], C.stat[j], 0.05, ft);
      if (dist < best) {
        best = dist;
        if (gm_out) *gm_out = C.moving[i];
        if (gs_out) *gs_out = C.stat[j];
      }
    }
  return best;
}

// How far the gripper's geometry extends along each end-effector axis (min/max, metres).
// Used to find the fingertips: the tool axis is the direction the fingers point.
static bool gripperExtent(const Arm& A, mjData* d, const double q[NJ], double mn[3], double mx[3]) {
  const mjModel* m = A.m;
  setQ(A, d, q);
  mj_kinematics(m, d);
  const double* pe = d->xpos + 3 * A.ee;
  const double* Re = d->xmat + 9 * A.ee;
  for (int j = 0; j < 3; j++) { mn[j] = 1e9; mx[j] = -1e9; }
  int n = 0;
  for (int g = 0; g < (int)m->ngeom; g++) {
    bool under = false;
    for (int k = m->geom_bodyid[g]; k > 0; k = m->body_parentid[k])
      if (k == A.ee) { under = true; break; }
    if (!under) continue;
    const double* c = m->geom_aabb + 6 * g;
    const double* R = d->geom_xmat + 9 * g;
    const double* P = d->geom_xpos + 3 * g;
    for (int corner = 0; corner < 8; corner++) {
      double loc[3] = {c[0] + ((corner & 1) ? c[3] : -c[3]), c[1] + ((corner & 2) ? c[4] : -c[4]),
                       c[2] + ((corner & 4) ? c[5] : -c[5])};
      double w[3];
      for (int i = 0; i < 3; i++) w[i] = P[i] + R[3 * i] * loc[0] + R[3 * i + 1] * loc[1] + R[3 * i + 2] * loc[2];
      for (int j = 0; j < 3; j++) {
        double v = 0;
        for (int i = 0; i < 3; i++) v += Re[3 * i + j] * (w[i] - pe[i]);  // R^T (w - p)
        mn[j] = std::min(mn[j], v);
        mx[j] = std::max(mx[j], v);
      }
    }
    n++;
  }
  return n > 0;
}

// ----------------------------------------------------------------------------
// Inverse kinematics
// ----------------------------------------------------------------------------
struct IKResult { double pos; double ori; };

// Solve a 5x5 linear system A x = b (Gaussian elimination, partial pivoting)
static bool solve5(double Am[NJ][NJ], const double b_in[NJ], double x[NJ]) {
  double M[NJ][NJ + 1];
  for (int i = 0; i < NJ; i++) {
    for (int j = 0; j < NJ; j++) M[i][j] = Am[i][j];
    M[i][NJ] = b_in[i];
  }
  for (int c = 0; c < NJ; c++) {
    int piv = c;
    for (int r = c + 1; r < NJ; r++)
      if (std::fabs(M[r][c]) > std::fabs(M[piv][c])) piv = r;
    if (std::fabs(M[piv][c]) < 1e-12) return false;
    if (piv != c) for (int j = 0; j <= NJ; j++) std::swap(M[piv][j], M[c][j]);
    for (int r = c + 1; r < NJ; r++) {
      double f = M[r][c] / M[c][c];
      for (int j = c; j <= NJ; j++) M[r][j] -= f * M[c][j];
    }
  }
  for (int i = NJ - 1; i >= 0; i--) {
    double s = M[i][NJ];
    for (int j = i + 1; j < NJ; j++) s -= M[i][j] * x[j];
    x[i] = s / M[i][i];
  }
  return true;
}

// Iterate q toward the target TCP position (and tool direction if enabled).
// q is used as the starting guess and is updated in place. `d` is scratch data.
static IKResult solveIK(const Arm& A, mjData* d, double q[NJ], const double target[3],
                        int max_iter) {
  const mjModel* m = A.m;
  const int nv = (int)m->nv;
  const double lambda = 0.03;      // damping
  const double max_step = 0.15;    // rad per iteration
  const double down[3] = {0, 0, -1};
  std::vector<double> jacp(3 * nv), jacr(3 * nv);
  IKResult res = {1e9, 1e9};

  for (int it = 0; it < max_iter; it++) {
    setQ(A, d, q);
    updateKin(A, d);

    double tcp[3];
    tcpWorld(A, d, tcp);
    double e[6] = {target[0] - tcp[0], target[1] - tcp[1], target[2] - tcp[2], 0, 0, 0};
    res.pos = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);

    res.ori = 0;
    if (A.use_orient) {
      double a[3];
      toolAxisWorld(A, d, a);
      // rotation vector that turns a toward `down`
      double c[3] = {a[1] * down[2] - a[2] * down[1], a[2] * down[0] - a[0] * down[2],
                     a[0] * down[1] - a[1] * down[0]};
      res.ori = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
      // if the axis points straight UP the cross product vanishes; nudge it
      if (res.ori < 1e-6 && a[0] * down[0] + a[1] * down[1] + a[2] * down[2] < 0) c[0] = 1e-2;
      for (int k = 0; k < 3; k++) e[3 + k] = A.w_orient * c[k];
    }

    if (res.pos < 1e-4 && (!A.use_orient || res.ori < 2e-3)) break;

    // Jacobian at the TCP point, for the 5 arm DOFs only
    double point[3];
    tcpWorld(A, d, point);
    mj_jac(m, d, jacp.data(), jacr.data(), point, A.ee);
    double J[6][NJ];
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < NJ; c++) {
        J[r][c] = jacp[r * nv + A.dadr[c]];
        J[3 + r][c] = A.use_orient ? A.w_orient * jacr[r * nv + A.dadr[c]] : 0.0;
      }

    double H[NJ][NJ], g[NJ], dq[NJ];
    for (int i = 0; i < NJ; i++) {
      for (int k = 0; k < NJ; k++) {
        double s = 0;
        for (int r = 0; r < 6; r++) s += J[r][i] * J[r][k];
        H[i][k] = s + (i == k ? lambda * lambda : 0.0);
      }
      double s = 0;
      for (int r = 0; r < 6; r++) s += J[r][i] * e[r];
      g[i] = s;
    }
    if (!solve5(H, g, dq)) break;

    double mx = 0;
    for (int i = 0; i < NJ; i++) mx = std::max(mx, std::fabs(dq[i]));
    double scale = (mx > max_step) ? max_step / mx : 1.0;
    for (int i = 0; i < NJ; i++) {
      q[i] += scale * dq[i];
      q[i] = std::min(std::max(q[i], A.lo[i]), A.hi[i]);
    }
  }
  return res;
}

// Random-restart IK: try many starting guesses, keep the solution closest to q_ref.
static bool solveIKGlobal(const Arm& A, mjData* d, const double target[3], const double q_ref[NJ],
                          double q_out[NJ], int tries, const Collider* C = nullptr,
                          bool* only_colliding = nullptr) {
  std::mt19937 rng(12345);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  bool found = false, colliding = false;
  double best_cost = 1e18;
  for (int t = 0; t < tries; t++) {
    double q[NJ];
    for (int i = 0; i < NJ; i++)
      q[i] = (t == 0) ? q_ref[i] : A.lo[i] + (A.hi[i] - A.lo[i]) * U(rng);
    IKResult r = solveIK(A, d, q, target, 300);
    bool ok = r.pos < 1e-3 && (!A.use_orient || r.ori < 0.05);
    if (!ok) continue;
    if (C && C->enabled && clearance(*C, A, d, q) < -C->margin) { colliding = true; continue; }
    double cost = 0;
    for (int i = 0; i < NJ; i++) cost += (q[i] - q_ref[i]) * (q[i] - q_ref[i]);
    if (cost < best_cost) {
      best_cost = cost;
      std::memcpy(q_out, q, sizeof(double) * NJ);
      found = true;
    }
  }
  if (only_colliding) *only_colliding = !found && colliding;
  return found;
}

// ----------------------------------------------------------------------------
// Trajectory
// ----------------------------------------------------------------------------
struct Frame {
  double q[NJ];
  int attached;  // 1 while the cube is held
  int phase;
};

static const char* PHASES[] = {"Start",    "Move above pick",  "Descend to cube", "Grasp",
                               "Lift",     "Transfer",         "Descend to place", "Release",
                               "Retreat",  "Return home"};

static double smoothstep(double s) { return s * s * (3 - 2 * s); }

// ----------------------------------------------------------------------------
// Find the surface the cube should rest on: the top of the largest static (non-moving,
// non-plane) geom, e.g. the base/table the arm is mounted on. Requires mj_forward().
// ----------------------------------------------------------------------------
struct TableInfo {
  bool found = false;
  double top = 0, xmin = 0, xmax = 0, ymin = 0, ymax = 0;
};

static TableInfo detectTable(const mjModel* m, const mjData* d) {
  struct G { int id; double top, x0, x1, y0, y1, area; };
  std::vector<G> gs;
  for (int g = 0; g < (int)m->ngeom; g++) {
    if (m->geom_type[g] == mjGEOM_PLANE) continue;
    if (m->body_weldid[m->geom_bodyid[g]] != 0) continue;  // moves with the arm / is free
    const double* c = m->geom_aabb + 6 * g;                // center(3), half-size(3), geom frame
    const double* R = d->geom_xmat + 9 * g;
    const double* P = d->geom_xpos + 3 * g;
    double ctr[3], ext[3];
    for (int i = 0; i < 3; i++) {
      ctr[i] = P[i] + R[3 * i] * c[0] + R[3 * i + 1] * c[1] + R[3 * i + 2] * c[2];
      ext[i] = std::fabs(R[3 * i]) * c[3] + std::fabs(R[3 * i + 1]) * c[4] + std::fabs(R[3 * i + 2]) * c[5];
    }
    G e = {g, ctr[2] + ext[2], ctr[0] - ext[0], ctr[0] + ext[0], ctr[1] - ext[1], ctr[1] + ext[1],
           4 * ext[0] * ext[1]};
    gs.push_back(e);
  }
  TableInfo t;
  if (gs.empty()) return t;
  std::sort(gs.begin(), gs.end(), [](const G& a, const G& b) { return a.area > b.area; });
  std::printf("Static geoms (largest footprint first; the first one is used as the table):\n");
  for (size_t i = 0; i < gs.size() && i < 6; i++) {
    const char* n = mj_id2name(m, mjOBJ_GEOM, gs[i].id);
    std::printf("  geom %3d %-18s top z=%.3f  x[%.3f, %.3f]  y[%.3f, %.3f]\n", gs[i].id,
                n ? n : "(unnamed)", gs[i].top, gs[i].x0, gs[i].x1, gs[i].y0, gs[i].y1);
  }
  t.found = true;
  t.top = gs[0].top; t.xmin = gs[0].x0; t.xmax = gs[0].x1; t.ymin = gs[0].y0; t.ymax = gs[0].y1;
  return t;
}

// ----------------------------------------------------------------------------
// GLFW / MuJoCo rendering boilerplate (same as fk_viewer)
// ----------------------------------------------------------------------------
static mjModel* m = nullptr;
static mjData* d = nullptr;
static mjvCamera cam;
static mjvOption opt;
static mjvScene scn;
static mjrContext con;
static mjvPerturb pert;
static bool btn_left = false, btn_middle = false, btn_right = false;
static double lastx = 0, lasty = 0;

static void mouseButton(GLFWwindow* w, int, int, int) {
  btn_left = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
  btn_middle = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
  btn_right = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
  glfwGetCursorPos(w, &lastx, &lasty);
}

static void mouseMove(GLFWwindow* w, double x, double y) {
  if (!btn_left && !btn_middle && !btn_right) return;
  double dx = x - lastx, dy = y - lasty;
  lastx = x; lasty = y;
  int width, height;
  glfwGetWindowSize(w, &width, &height);
  bool shift = glfwGetKey(w, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
               glfwGetKey(w, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
  mjtMouse action;
  if (btn_right)     action = shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
  else if (btn_left) action = shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
  else               action = mjMOUSE_ZOOM;
  mjv_moveCamera(m, action, dx / height, dy / height, &cam);
}

static void scroll(GLFWwindow*, double, double yoffset) {
  mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -0.05 * yoffset, &cam);
}

static void addMarker(const double pos[3], double radius, const float rgba[4]) {
  if (scn.ngeom >= scn.maxgeom) return;
  double size[3] = {radius, 0, 0};
  mjv_initGeom(&scn.geoms[scn.ngeom], mjGEOM_SPHERE, size, pos, nullptr, rgba);
  scn.ngeom++;
}

// ----------------------------------------------------------------------------
int main(int argc, char** argv) {
  // ---- command line ----
  std::string xml, ee_name = "gripper_Gripper";
  double pick[3] = {0.20, 0.10, -1}, place[3] = {0.18, -0.12, -1};  // z<0 -> rest on the table top
  double hover = 0.10, table_z_cli = 0;
  bool has_table_z = false, check_collisions = true, tcp_given = false, align_cube = true;
  double grasp_depth = -1;
  Arm A;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto num = [&](int k) { return (i + k < argc) ? std::atof(argv[i + k]) : 0.0; };
    if (a == "--ee" && i + 1 < argc)          { ee_name = argv[++i]; }
    else if (a == "--tcp" && i + 3 < argc)    { for (int k = 0; k < 3; k++) A.tcp[k] = num(k + 1); tcp_given = true; i += 3; }
    else if (a == "--pick" && i + 3 < argc)   { for (int k = 0; k < 3; k++) pick[k] = num(k + 1); i += 3; }
    else if (a == "--place" && i + 3 < argc)  { for (int k = 0; k < 3; k++) place[k] = num(k + 1); i += 3; }
    else if (a == "--hover" && i + 1 < argc)  { hover = num(1); i += 1; }
    else if (a == "--table-z" && i + 1 < argc) { table_z_cli = num(1); has_table_z = true; i += 1; }
    else if (a == "--tool-axis" && i + 1 < argc) {
      std::string t = argv[++i];
      double sign = 1;
      if (!t.empty() && (t[0] == '-' || t[0] == '+')) { sign = (t[0] == '-') ? -1 : 1; t = t.substr(1); }
      A.tool_axis[0] = A.tool_axis[1] = A.tool_axis[2] = 0;
      A.tool_axis[t == "y" ? 1 : (t == "z" ? 2 : 0)] = sign;
    }
    else if (a == "--grasp-depth" && i + 1 < argc) { grasp_depth = num(1); i += 1; }
    else if (a == "--down")                   { A.use_orient = true; }
    else if (a == "--no-down")                { A.use_orient = false; }
    else if (a == "--no-align")               { align_cube = false; }
    else if (a == "--no-check")               { check_collisions = false; }
    else if (a[0] != '-')                     { xml = a; }
    else { std::fprintf(stderr, "Unknown/incomplete option: %s\n", a.c_str()); return 1; }
  }
  if (xml.empty()) {
    std::fprintf(stderr, "Usage: %s pick_place_scene.xml [--ee NAME] [--tcp X Y Z] [--pick X Y Z] "
                         "[--place X Y Z] [--hover H] [--table-z Z] [--tool-axis x|-x|y|-y|z|-z] [--grasp-depth D] [--no-down] [--no-align] [--no-check]\n", argv[0]);
    return 1;
  }

  // ---- load model ----
  char error[1000] = "";
  m = mj_loadXML(xml.c_str(), nullptr, error, sizeof(error));
  if (!m) { std::fprintf(stderr, "Load error: %s\n", error); return 1; }
  d = mj_makeData(m);
  mjData* ik = mj_makeData(m);  // scratch data for IK

  if (!initArm(A, m, ee_name.c_str())) return 1;

  int cube_j = mj_name2id(m, mjOBJ_JOINT, "cube_joint");
  int cube_g = mj_name2id(m, mjOBJ_GEOM, "cube_geom");
  if (cube_j < 0 || cube_g < 0) {
    std::fprintf(stderr, "Need 'cube_joint' and 'cube_geom' (use pick_place_scene.xml).\n");
    return 1;
  }
  const int cube_qadr = m->jnt_qposadr[cube_j];
  const double half = m->geom_size[3 * cube_g];

  // Height of the surface the cube sits on (base/table top), unless given on the command line
  mj_forward(m, d);
  TableInfo tbl = detectTable(m, d);
  double table_z = has_table_z ? table_z_cli : (tbl.found ? tbl.top : 0.0);
  std::printf("Cube rests on z = %.3f m (%s)\n", table_z,
              has_table_z ? "from --table-z" : (tbl.found ? "top of the largest static geom" : "floor"));
  if (pick[2] < 0) pick[2] = table_z + half;
  if (place[2] < 0) place[2] = table_z + half;
  if (tbl.found && !has_table_z) {
    auto onTable = [&](const double p[3]) {
      return p[0] >= tbl.xmin && p[0] <= tbl.xmax && p[1] >= tbl.ymin && p[1] <= tbl.ymax;
    };
    if (!onTable(pick))  std::printf("Warning: pick (x=%.2f, y=%.2f) is outside the table's footprint.\n", pick[0], pick[1]);
    if (!onTable(place)) std::printf("Warning: place (x=%.2f, y=%.2f) is outside the table's footprint.\n", place[0], place[1]);
  }

  double pick_hover[3] = {pick[0], pick[1], pick[2] + hover};
  double place_hover[3] = {place[0], place[1], place[2] + hover};

  // ---- build the whole trajectory with IK ----
  std::vector<Frame> traj;
  double q[NJ] = {0, 0, 0, 0, 0};
  const double q_home[NJ] = {0, 0, 0, 0, 0};
  double worst = 0;

  {
    double gmn[3], gmx[3];
    if (gripperExtent(A, ik, q_home, gmn, gmx)) {
      std::printf("Gripper geometry extent in the end-effector frame (m):\n"
                  "  x[%.3f, %.3f]  y[%.3f, %.3f]  z[%.3f, %.3f]\n",
                  gmn[0], gmx[0], gmn[1], gmx[1], gmn[2], gmx[2]);
      int k = 0;
      for (int i = 0; i < 3; i++) if (A.tool_axis[i] != 0) k = i;
      double sgn = A.tool_axis[k];
      double tip = (sgn > 0) ? gmx[k] : -gmn[k];
      std::printf("Tool axis %c%c: the fingertips are %.3f m from the end-effector origin.\n",
                  sgn > 0 ? '+' : '-', "xyz"[k], tip);
      if (tip < 0.03)
        std::printf("Warning: the gripper barely extends along this axis. If the arm picks with the wrong\n"
                    "part, try the opposite direction (--tool-axis %c%c).\n", sgn > 0 ? '-' : '+', "xyz"[k]);
      if (!tcp_given) {
        double depth = (grasp_depth >= 0) ? grasp_depth : std::max(0.0, half - 0.005);
        A.tcp[0] = A.tcp[1] = A.tcp[2] = 0;
        A.tcp[k] = sgn * (tip - depth);
        std::printf("Grasp point (TCP) set automatically %.3f m along the tool axis "
                    "(fingertips %.1f mm past it). Override with --tcp.\n", tip - depth, depth * 1e3);
      }
    }
  }
  std::printf("Approach: %s\n", A.use_orient ? "tool axis pointing straight down" : "position only");
  double cube_q0[4] = {1, 0, 0, 0};  // initial cube orientation (aligned to the gripper below)

  // arm-vs-base/table collision model
  Collider C;
  if (check_collisions) buildCollider(C, A, ik, q_home, (int)m->jnt_bodyid[cube_j]);
  if (C.enabled)
    std::printf("Collision check on: %zu moving geoms vs %zu static geoms.\n", C.moving.size(), C.stat.size());

  const int NPH = 10;
  double phase_min[NPH];
  int phase_gm[NPH], phase_gs[NPH];
  for (int i = 0; i < NPH; i++) { phase_min[i] = 1.0; phase_gm[i] = phase_gs[i] = -1; }

  auto push = [&](const double qq[NJ], int phase, int att) {
    Frame f; std::memcpy(f.q, qq, sizeof(f.q)); f.phase = phase; f.attached = att;
    traj.push_back(f);
    if (C.enabled && traj.size() % 3 == 0) {
      int gm = -1, gs = -1;
      double c = clearance(C, A, ik, qq, &gm, &gs);
      if (c < phase_min[phase]) { phase_min[phase] = c; phase_gm[phase] = gm; phase_gs[phase] = gs; }
    }
  };
  auto hold = [&](const double qq[NJ], double T, int phase, int att) {
    int n = std::max(1, (int)(T / DT));
    for (int k = 0; k < n; k++) push(qq, phase, att);
  };
  auto blend = [&](const double a[NJ], const double b[NJ], double T, int phase, int att) {
    int n = std::max(1, (int)(T / DT));
    for (int k = 1; k <= n; k++) {
      double s = smoothstep((double)k / n), qq[NJ];
      for (int i = 0; i < NJ; i++) qq[i] = a[i] + s * (b[i] - a[i]);
      push(qq, phase, att);
    }
  };
  // straight line in Cartesian space, solving IK incrementally (qq is updated in place);
  // rec=false just moves qq along the line without recording frames
  auto cart = [&](double qq[NJ], const double p0[3], const double p1[3], double T, int phase, int att,
                  bool rec) {
    int n = std::max(1, (int)(T / DT));
    for (int k = 1; k <= n; k++) {
      double s = smoothstep((double)k / n), tgt[3];
      for (int i = 0; i < 3; i++) tgt[i] = p0[i] + s * (p1[i] - p0[i]);
      IKResult r = solveIK(A, ik, qq, tgt, 40);
      worst = std::max(worst, r.pos);
      if (rec) push(qq, phase, att);
    }
  };
  auto ikFailMsg = [&](const char* what, const double p[3], bool only_col) {
    if (only_col)
      std::fprintf(stderr,
                   "Every IK solution for the %s point (%.3f %.3f %.3f) collides with the base/table.\n"
                   "Try: moving it farther from the base, a different --grasp-depth or --tcp,\n"
                   "or --no-check to ignore.\n",
                   what, p[0], p[1], p[2]);
    else
      std::fprintf(stderr,
                   "IK failed: the %s point (%.3f %.3f %.3f) is not reachable.\n"
                   "Try a closer position, a different --tcp, or --no-down (position-only IK).\n",
                   what, p[0], p[1], p[2]);
  };

  hold(q_home, 0.5, 0, 0);

  // Solve the GRASP pose first (this is where collisions matter), then derive the hover pose by
  // moving straight up from it, so one consistent arm configuration is used throughout.
  bool only_col = false;
  double q_pk[NJ];
  if (!solveIKGlobal(A, ik, pick, q_home, q_pk, 120, &C, &only_col)) { ikFailMsg("pick", pick, only_col); return 1; }
  if (align_cube) {
    // The fingers close along the gripper's y axis. Turn the cube so its faces line up with it.
    setQ(A, ik, q_pk);
    updateKin(A, ik);
    const double* R = ik->xmat + 9 * A.ee;
    double hx = R[1], hy = R[4];  // horizontal part of the gripper y axis in the world
    if (std::hypot(hx, hy) > 0.5) {
      double yaw = std::atan2(hy, hx) - 0.5 * mjPI;
      cube_q0[0] = std::cos(0.5 * yaw); cube_q0[3] = std::sin(0.5 * yaw);
    }
  }
  double q_ph[NJ];
  std::memcpy(q_ph, q_pk, sizeof(q_ph));
  cart(q_ph, pick, pick_hover, 0.5, 1, 0, false);
  blend(q_home, q_ph, 2.0, 1, 0);
  std::memcpy(q, q_ph, sizeof(q));

  cart(q, pick_hover, pick, 1.5, 2, 0, true);
  hold(q, 0.5, 3, 0);
  cart(q, pick, pick_hover, 1.0, 4, 1, true);

  double q_pl[NJ];
  if (!solveIKGlobal(A, ik, place, q, q_pl, 120, &C, &only_col)) { ikFailMsg("place", place, only_col); return 1; }
  double q_plh[NJ];
  std::memcpy(q_plh, q_pl, sizeof(q_plh));
  cart(q_plh, place, place_hover, 0.5, 5, 1, false);
  blend(q, q_plh, 2.0, 5, 1);
  std::memcpy(q, q_plh, sizeof(q));

  cart(q, place_hover, place, 1.5, 6, 1, true);
  hold(q, 0.5, 7, 1);
  cart(q, place, place_hover, 1.0, 8, 0, true);
  blend(q, q_home, 2.0, 9, 0);
  hold(q_home, 0.5, 9, 0);

  std::printf("Trajectory: %zu frames (%.1f s). Worst Cartesian IK error along straight-line "
              "segments: %.2f mm\n", traj.size(), traj.size() * DT, worst * 1e3);
  if (worst > 2e-3)
    std::printf("Warning: some path points were not tracked accurately (arm near a singularity or "
                "at its reach limit).\n");

  if (C.enabled) {
    auto gname = [&](int g) {
      if (g < 0) return std::string("?");
      const char* gn = mj_id2name(m, mjOBJ_GEOM, g);
      const char* bn = mj_id2name(m, mjOBJ_BODY, m->geom_bodyid[g]);
      char buf[160];
      std::snprintf(buf, sizeof(buf), "geom %d%s%s (body %s)", g, gn ? " " : "", gn ? gn : "",
                    bn ? bn : "unnamed");
      return std::string(buf);
    };
    bool bad = false;
    std::printf("Clearance, arm vs static geometry (negative = penetration):\n");
    for (int i = 0; i < NPH; i++) {
      if (phase_gm[i] < 0) continue;
      bool v = phase_min[i] < -C.margin;
      bad = bad || v;
      std::printf("  %-18s min %+7.1f mm  %s %s %s\n", PHASES[i], phase_min[i] * 1e3,
                  v ? "COLLIDES:" : "ok:", gname(phase_gm[i]).c_str(), gname(phase_gs[i]).c_str());
    }
    if (bad)
      std::printf("Some of the motion passes through the base/table. Common fixes: set --tcp to the\n"
                  "fingertip centre (see the gripper extent above), raise --hover, move --pick/--place\n"
                  "away from the base, or approach from above with --down.\n");
  }

  // ---- window ----
  if (!glfwInit()) { std::fprintf(stderr, "Could not init GLFW\n"); return 1; }
  GLFWwindow* window = glfwCreateWindow(1200, 900, "IK pick and place", nullptr, nullptr);
  if (!window) { glfwTerminate(); return 1; }
  glfwMakeContextCurrent(window);
  glfwSwapInterval(1);

  mjv_defaultCamera(&cam);
  mjv_defaultOption(&opt);
  mjv_defaultPerturb(&pert);
  mjv_defaultScene(&scn);
  mjr_defaultContext(&con);
  mjv_makeScene(m, &scn, 2000);
  mjr_makeContext(m, &con, mjFONTSCALE_150);
  cam.type = mjCAMERA_FREE;
  cam.azimuth = 135; cam.elevation = -25;
  cam.distance = 2.0 * m->stat.extent;
  mju_copy3(cam.lookat, m->stat.center);

  glfwSetMouseButtonCallback(window, mouseButton);
  glfwSetCursorPosCallback(window, mouseMove);
  glfwSetScrollCallback(window, scroll);

  // ---- playback ----
  double cube_p[3] = {pick[0], pick[1], pick[2]}, cube_q[4] = {cube_q0[0], cube_q0[1], cube_q0[2], cube_q0[3]};
  double rel_p[3] = {0, 0, 0}, rel_q[4] = {1, 0, 0, 0};
  bool prev_attached = false;
  int prev_idx = 0;
  const double loop_len = traj.size() * DT + 1.0;  // 1 s pause before looping
  double t0 = glfwGetTime();

  while (!glfwWindowShouldClose(window)) {
    double t = std::fmod(glfwGetTime() - t0, loop_len);
    int idx = std::min((int)(t / DT), (int)traj.size() - 1);
    const Frame& f = traj[idx];

    if (idx < prev_idx) {  // new loop: put the cube back
      cube_p[0] = pick[0]; cube_p[1] = pick[1]; cube_p[2] = pick[2];
      for (int i = 0; i < 4; i++) cube_q[i] = cube_q0[i];
      prev_attached = false;
    }
    prev_idx = idx;

    // arm pose -> kinematics
    setQ(A, d, f.q);
    mj_kinematics(m, d);

    const double* pe = d->xpos + 3 * A.ee;
    const double* qe = d->xquat + 4 * A.ee;
    bool att = f.attached != 0;
    if (att && !prev_attached) {          // grasp: remember cube pose relative to the EE frame
      double qinv[4], diff[3] = {cube_p[0] - pe[0], cube_p[1] - pe[1], cube_p[2] - pe[2]};
      mju_negQuat(qinv, qe);
      mju_rotVecQuat(rel_p, diff, qinv);
      mju_mulQuat(rel_q, qinv, cube_q);
    } else if (!att && prev_attached) {   // release: set the cube down flat, keep its heading
      double R[9];
      mju_quat2Mat(R, cube_q);
      double yaw = std::atan2(R[3], R[0]);
      cube_q[0] = std::cos(0.5 * yaw); cube_q[1] = 0; cube_q[2] = 0; cube_q[3] = std::sin(0.5 * yaw);
      cube_p[2] = place[2];
    }
    if (att) {                            // carried: cube follows the end-effector
      double tmp[3];
      mju_rotVecQuat(tmp, rel_p, qe);
      for (int i = 0; i < 3; i++) cube_p[i] = pe[i] + tmp[i];
      mju_mulQuat(cube_q, qe, rel_q);
    }
    prev_attached = att;

    for (int i = 0; i < 3; i++) d->qpos[cube_qadr + i] = cube_p[i];
    for (int i = 0; i < 4; i++) d->qpos[cube_qadr + 3 + i] = cube_q[i];
    mj_forward(m, d);

    // draw
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
    mjv_updateScene(m, d, &opt, &pert, &cam, mjCAT_ALL, &scn);

    double tcp[3];
    tcpWorld(A, d, tcp);
    const float red[4] = {1.f, 0.f, 0.f, 0.9f}, green[4] = {0.f, 0.8f, 0.f, 0.5f},
                blue[4] = {0.2f, 0.4f, 1.f, 0.5f};
    double pk[3] = {pick[0], pick[1], pick[2]}, pl[3] = {place[0], place[1], place[2]};
    addMarker(tcp, 0.008, red);
    addMarker(pk, 0.012, green);
    addMarker(pl, 0.012, blue);

    mjr_render(viewport, &scn, &con);

    char line1[64], line2[96];
    std::snprintf(line1, sizeof(line1), "Phase\nTime");
    std::snprintf(line2, sizeof(line2), "%s\n%.1f s", PHASES[f.phase], t);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, line1, line2, &con);

    glfwSwapBuffers(window);
    glfwPollEvents();
  }

  mjv_freeScene(&scn);
  mjr_freeContext(&con);
  mj_deleteData(ik);
  mj_deleteData(d);
  mj_deleteModel(m);
  glfwTerminate();
  return 0;
}