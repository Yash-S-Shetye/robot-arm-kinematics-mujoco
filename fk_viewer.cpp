// fk_viewer.cpp
// Forward kinematics for a serial-chain arm in MuJoCo (C++), checked against MuJoCo's
// own kinematics, with a GLFW viewer that sweeps every joint through its range.
//
// Usage:  ./fk_viewer path/to/arm.xml [end_effector_body_or_site_name]
//
// The FK is computed ONLY from the compiled model's fixed data (body_pos, body_quat,
// jnt_pos, jnt_axis, qpos0) and the joint angles q. It does not read d->xpos.
// d->xpos is used afterwards purely as ground truth to verify our result.

#include <mujoco/mujoco.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// ----------------------------------------------------------------------------
// Tiny 4x4 homogeneous transform helpers (row-major)
// ----------------------------------------------------------------------------
using Mat4 = std::array<double, 16>;

static Mat4 identity() {
  return {1, 0, 0, 0,
          0, 1, 0, 0,
          0, 0, 1, 0,
          0, 0, 0, 1};
}

static Mat4 mul(const Mat4& A, const Mat4& B) {
  Mat4 C{};
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      for (int k = 0; k < 4; k++) C[4 * i + j] += A[4 * i + k] * B[4 * k + j];
  return C;
}

// Pure translation
static Mat4 transl(const double p[3]) {
  Mat4 T = identity();
  T[3] = p[0]; T[7] = p[1]; T[11] = p[2];
  return T;
}

// Rotation from a MuJoCo quaternion (w, x, y, z)
static Mat4 rotQuat(const double q[4]) {
  double R[9];
  mju_quat2Mat(R, q);
  Mat4 T = identity();
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) T[4 * i + j] = R[3 * i + j];
  return T;
}

// Rotation of `angle` radians about a unit axis
static Mat4 rotAxis(const double axis[3], double angle) {
  double q[4];
  mju_axisAngle2Quat(q, axis, angle);
  return rotQuat(q);
}

// Pose from position + quaternion (how <body pos quat> and <site pos quat> are stored)
static Mat4 pose(const double p[3], const double q[4]) {
  return mul(transl(p), rotQuat(q));
}

// ----------------------------------------------------------------------------
// Forward kinematics: world -> target body (optionally -> a site on that body)
//
//   T = prod over bodies b in chain [  T_parent_to_b  *  prod over joints j of b [ J_j(q) ] ]
//
// hinge J = Trans(a) * Rot(axis, q - q0) * Trans(-a)      (a = joint anchor in body frame)
// slide J = Trans(axis * (q - q0))
//
// This is exactly what mj_kinematics() does internally for each body.
// ----------------------------------------------------------------------------
static Mat4 forwardKinematics(const mjModel* m, const double* qpos, int target_body,
                              int site_id /* -1 if none */) {
  // Collect the chain root -> target
  std::vector<int> chain;
  for (int b = target_body; b > 0; b = m->body_parentid[b]) chain.push_back(b);
  std::reverse(chain.begin(), chain.end());

  Mat4 T = identity();  // world frame (body 0)
  for (int b : chain) {
    // Fixed offset from parent body frame to this body frame
    T = mul(T, pose(m->body_pos + 3 * b, m->body_quat + 4 * b));

    // Joints attached to this body, in the order they were declared
    for (int k = 0; k < m->body_jntnum[b]; k++) {
      int j = m->body_jntadr[b] + k;
      int adr = m->jnt_qposadr[j];
      const double* axis = m->jnt_axis + 3 * j;
      const double* anchor = m->jnt_pos + 3 * j;
      double q = qpos[adr] - m->qpos0[adr];

      if (m->jnt_type[j] == mjJNT_HINGE) {
        double neg[3] = {-anchor[0], -anchor[1], -anchor[2]};
        T = mul(T, transl(anchor));
        T = mul(T, rotAxis(axis, q));
        T = mul(T, transl(neg));
      } else if (m->jnt_type[j] == mjJNT_SLIDE) {
        double p[3] = {axis[0] * q, axis[1] * q, axis[2] * q};
        T = mul(T, transl(p));
      } else {
        std::fprintf(stderr, "Warning: joint %d is free/ball; skipped by this FK.\n", j);
      }
    }
  }

  if (site_id >= 0) T = mul(T, pose(m->site_pos + 3 * site_id, m->site_quat + 4 * site_id));
  return T;
}

// ----------------------------------------------------------------------------
// Drive the joints kinematically: each joint sweeps a sine across its range
// ----------------------------------------------------------------------------
static void setJointAngles(const mjModel* m, mjData* d, double t) {
  for (int j = 0; j < m->njnt; j++) {
    if (m->jnt_type[j] != mjJNT_HINGE && m->jnt_type[j] != mjJNT_SLIDE) continue;
    double lo, hi;
    if (m->jnt_limited[j]) {
      lo = m->jnt_range[2 * j];
      hi = m->jnt_range[2 * j + 1];
    } else {
      lo = (m->jnt_type[j] == mjJNT_HINGE) ? -0.8 : -0.03;
      hi = -lo;
    }
    double mid = 0.5 * (lo + hi);
    double amp = 0.45 * (hi - lo);  // stay inside the limits
    d->qpos[m->jnt_qposadr[j]] = mid + amp * std::sin(2.0 * mjPI * 0.15 * t + 0.9 * j);
  }
}

// ----------------------------------------------------------------------------
// GLFW / MuJoCo rendering boilerplate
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
  if (btn_right)       action = shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
  else if (btn_left)   action = shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
  else                 action = mjMOUSE_ZOOM;
  mjv_moveCamera(m, action, dx / height, dy / height, &cam);
}

static void scroll(GLFWwindow*, double, double yoffset) {
  mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -0.05 * yoffset, &cam);
}

// ----------------------------------------------------------------------------
int main(int argc, char** argv) {
  bool dynamic = false;
  std::vector<std::string> args;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--dynamic") dynamic = true;
    else args.push_back(argv[i]);
  }
  if (args.empty()) {
    std::fprintf(stderr,
                 "Usage: %s model.xml [end_effector_body_or_site] [--dynamic]\n"
                 "  --dynamic : drive the position actuators and use mj_step (physics)\n"
                 "              instead of setting joint angles directly\n", argv[0]);
    return 1;
  }

  char error[1000] = "";
  m = mj_loadXML(args[0].c_str(), nullptr, error, sizeof(error));
  if (!m) { std::fprintf(stderr, "Load error: %s\n", error); return 1; }
  d = mj_makeData(m);

  // Choose the end effector: given name (body, then site), else the last body in the model
  int target_body = m->nbody - 1, site_id = -1;
  if (args.size() >= 2) {
    int b = mj_name2id(m, mjOBJ_BODY, args[1].c_str());
    if (b >= 0) {
      target_body = b;
    } else {
      int s = mj_name2id(m, mjOBJ_SITE, args[1].c_str());
      if (s < 0) {
        std::fprintf(stderr, "No body or site named '%s'. Bodies in model:\n", args[1].c_str());
        for (int i = 0; i < m->nbody; i++)
          std::fprintf(stderr, "  %d: %s\n", i, mj_id2name(m, mjOBJ_BODY, i));
        return 1;
      }
      site_id = s;
      target_body = m->site_bodyid[s];
    }
  }
  const char* tn = mj_id2name(m, mjOBJ_BODY, target_body);
  std::printf("End effector body: %s (id %d)%s\n", tn ? tn : "(unnamed)", target_body,
              site_id >= 0 ? " + site offset" : "");
  std::printf("nq=%ld  njnt=%ld  nbody=%ld  nu=%ld\n", (long)m->nq, (long)m->njnt,
              (long)m->nbody, (long)m->nu);

  std::printf("\nBodies (id: name, parent, #joints):\n");
  for (int i = 0; i < m->nbody; i++) {
    const char* n = mj_id2name(m, mjOBJ_BODY, i);
    std::printf("  %2d: %-30s parent=%d joints=%d\n", i, n ? n : "(unnamed)",
                m->body_parentid[i], m->body_jntnum[i]);
  }
  std::printf("Sites:\n");
  for (int i = 0; i < m->nsite; i++) {
    const char* n = mj_id2name(m, mjOBJ_SITE, i);
    std::printf("  %2d: %s (body %d)\n", i, n ? n : "(unnamed)", m->site_bodyid[i]);
  }
  std::printf("\n");

  // Window + MuJoCo visualization objects
  if (!glfwInit()) { std::fprintf(stderr, "Could not init GLFW\n"); return 1; }
  GLFWwindow* window = glfwCreateWindow(1200, 900, "FK viewer", nullptr, nullptr);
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
  cam.azimuth = 135; cam.elevation = -20;
  cam.distance = 2.5 * m->stat.extent;
  mju_copy3(cam.lookat, m->stat.center);

  glfwSetMouseButtonCallback(window, mouseButton);
  glfwSetCursorPosCallback(window, mouseMove);
  glfwSetScrollCallback(window, scroll);

  double last_print = 0;
  while (!glfwWindowShouldClose(window)) {
    double t = glfwGetTime();

    // 1) Move the arm
    if (dynamic) {
      // Physics: command target angles to the position actuators and step in real time
      for (int i = 0; i < m->nu; i++)
        d->ctrl[i] = 0.6 * std::sin(2.0 * mjPI * 0.15 * t + 0.9 * i);
      while (d->time < t) mj_step(m, d);
    } else {
      // Pure kinematics: write joint angles directly, no mj_step
      setJointAngles(m, d, t);
    }

    // 2) MuJoCo's own FK, used for rendering and as ground truth
    mj_forward(m, d);

    // 3) Our FK
    Mat4 T = forwardKinematics(m, d->qpos, target_body, site_id);
    double ours[3] = {T[3], T[7], T[11]};

    const double* ref = (site_id >= 0) ? d->site_xpos + 3 * site_id
                                       : d->xpos + 3 * target_body;
    double err = std::sqrt((ours[0] - ref[0]) * (ours[0] - ref[0]) +
                           (ours[1] - ref[1]) * (ours[1] - ref[1]) +
                           (ours[2] - ref[2]) * (ours[2] - ref[2]));

    if (t - last_print > 1.0) {
      last_print = t;
      std::printf("EE pos (ours): [% .4f % .4f % .4f]   |error vs MuJoCo| = %.2e\n",
                  ours[0], ours[1], ours[2], err);
    }

    // 4) Render, plus a red sphere at OUR end-effector position
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
    mjv_updateScene(m, d, &opt, &pert, &cam, mjCAT_ALL, &scn);
    if (scn.ngeom < scn.maxgeom) {
      double size[3] = {0.02, 0, 0};
      float rgba[4] = {1.f, 0.f, 0.f, 0.9f};
      mjv_initGeom(&scn.geoms[scn.ngeom], mjGEOM_SPHERE, size, ours, nullptr, rgba);
      scn.ngeom++;
    }
    mjr_render(viewport, &scn, &con);
    glfwSwapBuffers(window);
    glfwPollEvents();
  }

  mjv_freeScene(&scn);
  mjr_freeContext(&con);
  mj_deleteData(d);
  mj_deleteModel(m);
  glfwTerminate();
  return 0;
}