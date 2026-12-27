"""Two ALOHA arms fold a towel in half in MuJoCo. Saves camera videos and per-frame actions.

Usage: fold.py <scene_dir> <out_dir> [seed]
  scene_dir: a working copy of the Menagerie `aloha` folder (scene.xml + assets).
  seed:      changes towel position and colour. 0 = centred blue towel.

Shortcuts, stated plainly:
  - Grasping is a pin: when a gripper closes, the towel points under it are attached to it.
  - The towel collides with the table and itself, not with the robot.
"""
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

FPS, SUBSTEPS, SECONDS = 30, 20, 6.1       # ends when the arms are home: no idle tail
N, SPACING = 21, 0.015                      # towel: 21 x 21 points, 1.5 cm apart -> 30 cm square
CAMERAS = ("top_cam", "wrist_cam_left", "wrist_cam_right")
ARMS = ("left", "right")
OPEN, SHUT = 0.037, 0.002
T_HOVER, T_DOWN, T_GRASP, T_CARRY, T_RELEASE, T_HOME = 1.0, 1.8, 2.1, 4.3, 4.9, 6.0

SCENE = """<mujoco model="aloha_towel">
  <include file="scene.xml"/>
  <option timestep="{dt}"/>
  <size memory="400M"/>
  <worldbody>
    <camera name="top_cam" pos="0 0.02 1.15" xyaxes="1 0 0 0 1 0" fovy="50"/>
    <geom name="cloth_table" type="box" pos="0 0 -0.1009" size="0.61 0.37 0.1" contype="4" conaffinity="0" rgba="0 0 0 0"/>
    <flexcomp name="towel" type="grid" dim="2" count="{n} {n} 1" spacing="{s} {s} {s}" pos="{x} {y} 0.012"
              radius="0.004" mass="0.08" rgba="{rgb} 1">
      <contact condim="3" contype="0" conaffinity="4" selfcollide="auto" friction="1.0"/>
      <edge equality="true" damping="0.002"/>
      <elasticity young="8e3" poisson="0.1" thickness="0.001" damping="1e-4" elastic2d="bend"/>
    </flexcomp>
  </worldbody>
  <equality>
{pins}
  </equality>
</mujoco>
"""


def pinned_vertices(arm):
    """The 2 x 2 towel points at the near corner each gripper holds."""
    xs = (0, 1) if arm == "left" else (N - 1, N - 2)
    return [ix * N + iy for ix in xs for iy in (0, 1)]


def write_scene(scene_dir, seed):
    rng = np.random.default_rng(seed)
    x, y = (0.0, 0.02) if seed == 0 else (rng.uniform(-0.03, 0.03), 0.02 + rng.uniform(-0.03, 0.03))
    rgb = (0.15, 0.35, 0.75) if seed == 0 else rng.uniform(0.1, 0.9, 3)
    pins = "\n".join(
        f'    <connect name="pin_{arm}_{v}" body1="towel_{v}" body2="{arm}/gripper_link" anchor="0 0 0" active="false"/>'
        for arm in ARMS for v in pinned_vertices(arm))
    path = scene_dir / f"towel_scene_{seed}.xml"
    path.write_text(SCENE.format(dt=1 / FPS / SUBSTEPS, n=N, s=SPACING, x=round(x, 4), y=round(y, 4),
                                 rgb=" ".join(f"{c:.3f}" for c in rgb), pins=pins))
    return path, np.array([x, y]), [round(float(c), 3) for c in rgb], (1.0 if seed == 0 else float(rng.uniform(0.45, 1.3)))


def smooth(s):
    s = min(1.0, max(0.0, s))
    return s * s * (3 - 2 * s)


def gripper_target(t, arm, centre, neutral):
    """Where the gripper tip should be at time t, and how far the jaws are open."""
    half = (N - 1) * SPACING / 2
    side = -1 if arm == "left" else 1
    near = np.array([centre[0] + side * (half - 0.012), centre[1] - half + 0.012, 0.016])
    far = np.array([near[0] + side * 0.012, centre[1] + half + 0.03, 0.022])      # a little past the far edge: the cloth springs back
    hover = near + (0, 0, 0.10)
    if t < T_HOVER:
        return neutral + (hover - neutral) * smooth(t / T_HOVER), OPEN
    if t < T_DOWN:
        return hover + (near - hover) * smooth((t - T_HOVER) / (T_DOWN - T_HOVER)), OPEN
    if t < T_GRASP:
        return near, OPEN + (SHUT - OPEN) * smooth((t - T_DOWN) / (T_GRASP - T_DOWN))
    if t < T_CARRY:
        s = smooth((t - T_GRASP) / (T_CARRY - T_GRASP))
        p = near + (far - near) * s
        p[2] += 0.17 * math.sin(math.pi * s)
        return p, SHUT
    if t < T_RELEASE:
        return far, SHUT + (OPEN - SHUT) * smooth((t - T_CARRY) / (T_RELEASE - T_CARRY))
    up = far + (0, 0, 0.10)
    s = smooth((t - T_RELEASE) / (T_HOME - T_RELEASE))
    return (far + (up - far) * (s * 2) if s < 0.5 else up + (neutral - up) * (s * 2 - 1)), OPEN


class Arm:
    def __init__(self, model, name):
        self.site = model.site(f"{name}/gripper").id
        self.base = model.body(f"{name}/base_link").pos.copy()
        joints = [model.joint(f"{name}/{j}").id for j in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")]
        self.qadr, self.dadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.range = model.jnt_range[joints]
        self.ctrl = [model.actuator(f"{name}/{j}").id for j in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")]
        self.grip = model.actuator(f"{name}/gripper").id
        self.link = model.body(f"{name}/gripper_link").id
        self.pins = [(model.equality(f"pin_{name}_{v}").id, v) for v in pinned_vertices(name)]

    def solve(self, model, scratch, target):
        """Joint angles that put the gripper tip on target, pointing down and away from the arm's base."""
        out = target[:2] - self.base[:2]
        aim = np.array([*(0.45 * out / np.linalg.norm(out)), -0.89])
        aim /= np.linalg.norm(aim)
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        for _ in range(60):
            mujoco.mj_kinematics(model, scratch)
            mujoco.mj_comPos(model, scratch)
            err = np.r_[target - scratch.site_xpos[self.site], 0.3 * np.cross(scratch.site_xmat[self.site].reshape(3, 3)[:, 0], aim)]
            if np.linalg.norm(err) < 1e-4:
                break
            mujoco.mj_jacSite(model, scratch, jp, jr, self.site)
            j = np.r_[jp[:, self.dadr], 0.3 * jr[:, self.dadr]]
            step = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), err)
            scratch.qpos[self.qadr] = np.clip(scratch.qpos[self.qadr] + np.clip(step, -0.2, 0.2), self.range[:, 0], self.range[:, 1])
        return scratch.qpos[self.qadr].copy(), float(np.linalg.norm(err[:3]))


def set_pins(model, data, arm, on):
    for eq, v in arm.pins:
        if on:                                # remember where each point sits relative to the gripper right now
            rel = data.xmat[arm.link].reshape(3, 3).T @ (data.flexvert_xpos[v] - data.xpos[arm.link])
            model.eq_data[eq, 0:3], model.eq_data[eq, 3:6] = 0, rel
        data.eq_active[eq] = on


def main():
    scene_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    out_dir.mkdir(parents=True, exist_ok=True)
    scene, centre, rgb, light = write_scene(scene_dir, seed)
    model = mujoco.MjModel.from_xml_path(str(scene))
    scene.unlink()
    model.vis.headlight.diffuse[:] = np.clip(model.vis.headlight.diffuse * light, 0, 1)
    model.light_diffuse[:] = np.clip(model.light_diffuse * light, 0, 1)
    data, scratch = mujoco.MjData(model), mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_resetDataKeyframe(model, scratch, 0)
    mujoco.mj_forward(model, data)
    arms = {name: Arm(model, name) for name in ARMS}
    neutral = {name: data.site_xpos[arm.site].copy() for name, arm in arms.items()}
    for _ in range(300):                      # let the towel settle on the table
        mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, 480, 640)
    for cam in CAMERAS:
        (out_dir / "frames" / cam).mkdir(parents=True, exist_ok=True)
    rows, held, worst = [], False, 0.0
    for frame in range(int(FPS * SECONDS)):
        t = frame / FPS
        for name, arm in arms.items():
            target, jaws = gripper_target(t, name, centre, neutral[name])
            q, miss = arm.solve(model, scratch, target)
            worst = max(worst, miss)
            data.ctrl[arm.ctrl], data.ctrl[arm.grip] = q, jaws
        hold = T_GRASP - 0.1 <= t < T_CARRY + 0.45       # keep hold a moment so the fold settles
        if hold != held:
            for arm in arms.values():
                set_pins(model, data, arm, hold)
            held = hold
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)
        for cam in CAMERAS:
            renderer.update_scene(data, cam)
            Image.fromarray(renderer.render()).save(out_dir / "frames" / cam / f"{frame:04d}.png")
        rows.append([frame, round(t, 4), *np.round(data.ctrl, 5), *np.round(data.qpos[:16], 5), int(held)])

    with open(out_dir / "episode.csv", "w", newline="") as f:
        writer = csv.writer(f)
        names = [model.actuator(i).name for i in range(model.nu)]
        writer.writerow(["frame", "t", *[f"action.{n}" for n in names], *[f"state.{model.joint(i).name}" for i in range(16)], "holding"])
        writer.writerows(rows)
    for cam in CAMERAS:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(out_dir / "frames" / cam / "%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_dir / f"{cam}.mp4")], check=True)

    v = data.flexvert_xpos.reshape(N, N, 3)
    gap = np.linalg.norm(v[:, 0, :2] - v[:, N - 1, :2], axis=1)       # moved edge vs far edge, seen from above
    depth = np.ptp(v[:, :, 1])
    print(f"seed {seed}, towel centre {centre.round(3)}, frames {len(rows)}")
    print(f"moved edge y {v[:, 0, 1].mean():.3f} (corners {v[0, 0, 1]:.3f} {v[N - 1, 0, 1]:.3f}), far edge y {v[:, N - 1, 1].mean():.3f}, fold line y {v[:, :, 1].min():.3f}")
    print(f"largest IK miss {worst * 1000:.1f} mm")
    print(f"edge-to-edge gap after fold: mean {gap.mean() * 100:.1f} cm, max {gap.max() * 100:.1f} cm")
    print(f"towel depth {depth * 100:.1f} cm (30.0 before, about 15 if folded in half), top height {v[:, :, 2].max() * 100:.1f} cm")
    ok = bool(gap.mean() < 0.04 and depth < 0.19)
    print("success" if ok else "FAILED fold check")
    (out_dir / "episode.json").write_text(json.dumps({"seed": seed, "success": ok, "towel_centre": [round(float(c), 4) for c in centre], "towel_rgb": rgb,
        "light": round(light, 3), "edge_gap_cm": round(float(gap.mean() * 100), 2), "depth_cm": round(float(depth * 100), 2), "ik_miss_mm": round(worst * 1000, 2), "frames": len(rows), "fps": FPS}))
    if "--keep-frames" not in sys.argv:
        shutil.rmtree(out_dir / "frames")


if __name__ == "__main__":
    main()
