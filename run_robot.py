"""Load a real robot model in MuJoCo, move it, and save video plus the per-frame data.

Usage: run_robot.py <scene.xml> <out_dir>
Writes <out_dir>/frames/*.png, <out_dir>/episode.csv (action + joint state per frame).
"""
import csv
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

FPS, SECONDS, WIDTH, HEIGHT = 30, 6, 640, 480

scene, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
frames_dir = out_dir / "frames"
frames_dir.mkdir(parents=True, exist_ok=True)

model = mujoco.MjModel.from_xml_path(str(scene))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home"))
home = data.ctrl.copy()

print(f"joints {model.njnt}, actuators {model.nu}, bodies {model.nbody}, physics step {model.opt.timestep * 1000:.0f} ms")

camera = mujoco.MjvCamera()
camera.lookat[:] = (0.3, 0.0, 0.45)
camera.distance, camera.azimuth, camera.elevation = 2.0, 135, -20

renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
steps_per_frame = round(1 / FPS / model.opt.timestep)
rows = []
for frame in range(FPS * SECONDS):
    t = frame / FPS
    # The action: a target angle for each of the 7 joints, and the gripper (0 closed, 255 open).
    action = home.copy()
    action[0] = 0.9 * math.sin(2 * math.pi * t / 6)           # swing the base
    action[1] = 0.5 * math.sin(2 * math.pi * t / 3)           # lean the shoulder
    action[3] = home[3] + 0.6 * math.sin(2 * math.pi * t / 3)  # bend the elbow
    action[7] = 255 if int(t) % 2 == 0 else 0                 # open / close each second
    data.ctrl[:] = action
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)
    renderer.update_scene(data, camera)
    Image.fromarray(renderer.render()).save(frames_dir / f"{frame:04d}.png")
    rows.append([frame, round(t, 4), *np.round(action, 4), *np.round(data.qpos, 4)])

with open(out_dir / "episode.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["frame", "t", *[f"action_{i}" for i in range(model.nu)], *[f"qpos_{i}" for i in range(model.nq)]])
    writer.writerows(rows)

target, actual = np.array([r[2:9] for r in rows]), np.array([r[10:17] for r in rows])
print(f"frames {len(rows)}, largest gap between commanded and actual joint angle {np.abs(target - actual).max():.3f} rad")
