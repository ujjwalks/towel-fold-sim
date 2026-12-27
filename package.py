"""Package fold episodes into the LeRobot v3.0 layout (same layout as lerobot/high_quality_folding).

Usage: package.py <batch_dir> <dataset_dir>
  batch_dir:   folders ep_NNN/ written by fold.py (episode.csv, episode.json, one mp4 per camera)
  dataset_dir: output; replaced if it exists

Only episodes that passed the fold check are packaged.
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TASK = "Fold the towel in half"
CAMERAS = {"top_cam": "observation.images.top", "wrist_cam_left": "observation.images.left_wrist", "wrist_cam_right": "observation.images.right_wrist"}
JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
ACTION_COLS = [f"action.{arm}/{j}" for arm in ("left", "right") for j in (*JOINTS, "gripper")]
STATE_COLS = [f"state.{arm}/{j}" for arm in ("left", "right") for j in (*JOINTS, "left_finger")]
NAMES = [f"{arm}_{j}.pos" for arm in ("left", "right") for j in (*JOINTS, "gripper")]
# Phase boundaries in seconds, from the script in fold.py. These are exact, not guessed.
SUBTASKS = (("reach the two near corners", 0.0, 1.8), ("grasp the corners", 1.8, 2.1), ("fold the edge over", 2.1, 4.3),
            ("release", 4.3, 4.9), ("return home", 4.9, 6.1))
WIDTH, HEIGHT = 640, 480


def stats(x):
    x = np.asarray(x, np.float64)
    x = x.reshape(len(x), -1)
    q = np.quantile(x, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
    out = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)]),
           "q01": q[0], "q10": q[1], "q50": q[2], "q90": q[3], "q99": q[4]}
    return {k: v.tolist() for k, v in out.items()}


def image_stats(samples):
    """samples: frames x height x width x 3, 0..1 -> per-channel stats shaped [3][1][1] like LeRobot's."""
    flat = samples.reshape(-1, 3)
    s = stats(flat)
    return {k: (v if k == "count" else [[[c]] for c in v]) for k, v in s.items()}


def sample_frames(video):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-vf", "fps=2,scale=160:120", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 120, 160, 3) / 255.0


def main():
    batch, out = Path(sys.argv[1]), Path(sys.argv[2])
    episodes = []
    for d in sorted(batch.glob("ep_*")):
        if (d / "episode.json").exists():
            info = json.loads((d / "episode.json").read_text())
            if info["success"]:
                episodes.append((d, info))
    if out.exists():
        shutil.rmtree(out)
    (out / "meta/episodes/chunk-000").mkdir(parents=True)
    (out / "data/chunk-000").mkdir(parents=True)
    fps = episodes[0][1]["fps"]

    frames = {k: [] for k in ("action", "observation.state", "timestamp", "frame_index", "episode_index", "index", "task_index")}
    meta, image_samples, index = [], {key: [] for key in CAMERAS.values()}, 0
    for ep, (d, info) in enumerate(episodes):
        with open(d / "episode.csv") as f:
            rows = list(csv.DictReader(f))
        n = len(rows)
        action = np.array([[float(r[c]) for c in ACTION_COLS] for r in rows], np.float32)
        state = np.array([[float(r[c]) for c in STATE_COLS] for r in rows], np.float32)
        frames["action"] += action.tolist()
        frames["observation.state"] += state.tolist()
        frames["timestamp"] += [i / fps for i in range(n)]
        frames["frame_index"] += list(range(n))
        frames["episode_index"] += [ep] * n
        frames["index"] += list(range(index, index + n))
        frames["task_index"] += [0] * n
        row = {"episode_index": ep, "tasks": [TASK], "length": n, "data/chunk_index": 0, "data/file_index": 0,
               "dataset_from_index": index, "dataset_to_index": index + n, "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0,
               "subtask_names": [s[0] for s in SUBTASKS], "subtask_start_frames": [round(s[1] * fps) for s in SUBTASKS],
               "subtask_end_frames": [min(n, round(s[2] * fps)) for s in SUBTASKS],
               "sim/seed": info["seed"], "sim/towel_x": info["towel_centre"][0], "sim/towel_y": info["towel_centre"][1],
               "sim/towel_rgb": info["towel_rgb"], "sim/light": info["light"], "sim/edge_gap_cm": info["edge_gap_cm"]}
        for key in CAMERAS.values():
            row |= {f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": 0,
                    f"videos/{key}/from_timestamp": ep * n / fps, f"videos/{key}/to_timestamp": (ep + 1) * n / fps}
        per_feature = {"action": stats(action), "observation.state": stats(state), "timestamp": stats(np.arange(n) / fps),
                       "frame_index": stats(np.arange(n)), "episode_index": stats(np.full(n, ep)), "index": stats(np.arange(index, index + n)),
                       "task_index": stats(np.zeros(n))}
        for cam, key in CAMERAS.items():
            samples = sample_frames(d / f"{cam}.mp4")
            image_samples[key].append(samples)
            per_feature[key] = image_stats(samples)
        for feature, s in per_feature.items():
            row |= {f"stats/{feature}/{k}": v for k, v in s.items()}
        meta.append(row)
        index += n

    pq.write_table(pa.table({
        "action": pa.array(frames["action"], pa.list_(pa.float32())), "observation.state": pa.array(frames["observation.state"], pa.list_(pa.float32())),
        "timestamp": pa.array(frames["timestamp"], pa.float32()), **{k: pa.array(frames[k], pa.int64()) for k in ("frame_index", "episode_index", "index", "task_index")},
    }), out / "data/chunk-000/file-000.parquet")
    pq.write_table(pa.Table.from_pylist(meta), out / "meta/episodes/chunk-000/file-000.parquet")
    pd.DataFrame({"task_index": [0]}, index=[TASK]).to_parquet(out / "meta/tasks.parquet")      # the task text is the index, as LeRobot expects

    for cam, key in CAMERAS.items():                       # one bundled video per camera, episodes back to back
        folder = out / "videos" / key / "chunk-000"
        folder.mkdir(parents=True)
        listing = out / f"concat_{cam}.txt"
        listing.write_text("".join(f"file '{(d / f'{cam}.mp4').resolve()}'\n" for d, _ in episodes))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(folder / "file-000.mp4")], check=True)
        listing.unlink()

    video = {"dtype": "video", "shape": [HEIGHT, WIDTH, 3], "names": ["height", "width", "channels"],
             "info": {"video.height": HEIGHT, "video.width": WIDTH, "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                      "video.fps": fps, "video.channels": 3, "has_audio": False}}
    scalar = lambda dtype: {"dtype": dtype, "shape": [1], "names": None}
    (out / "meta/info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "robot_type": "aloha_sim_mujoco", "total_episodes": len(episodes), "total_frames": index, "total_tasks": 1,
        "chunks_size": 1000, "data_files_size_in_mb": 100, "video_files_size_in_mb": 200, "fps": fps, "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {"action": {"dtype": "float32", "names": NAMES, "shape": [len(NAMES)]}, "observation.state": {"dtype": "float32", "names": NAMES, "shape": [len(NAMES)]},
                     **{key: video for key in CAMERAS.values()}, "timestamp": scalar("float32"), **{k: scalar("int64") for k in ("frame_index", "episode_index", "index", "task_index")}},
    }, indent=2))
    total = {"action": stats(frames["action"]), "observation.state": stats(frames["observation.state"]), "timestamp": stats(frames["timestamp"]),
             **{k: stats(frames[k]) for k in ("frame_index", "episode_index", "index", "task_index")},
             **{key: image_stats(np.concatenate(v)) for key, v in image_samples.items()}}
    (out / "meta/stats.json").write_text(json.dumps(total))
    print(f"packaged {len(episodes)} episodes, {index} frames -> {out}")


if __name__ == "__main__":
    main()
