# towel-fold-sim

Two simulated robot arms fold a towel in half, and every episode is saved as robot training data: camera video, actions and joint states, in [LeRobot](https://github.com/huggingface/lerobot) v3.0 format.

It runs on a laptop. No GPU, no robot.

![Two arms folding a towel, seen from four cameras](media/fold.gif)

This is a learning project. The goal was to walk the whole path once: generate synthetic data, check its quality, find a fault, fix the generator and check again.

## What it does

1. **Loads a real robot model.** [ALOHA](https://github.com/google-deepmind/mujoco_menagerie/tree/main/aloha), a two-arm robot, from Google DeepMind's MuJoCo Menagerie.
2. **Simulates a towel** as cloth in [MuJoCo](https://mujoco.org): a 30 cm square made of 441 linked points.
3. **Runs a scripted fold.** Both arms reach the near corners, grasp, carry the edge over in an arc, release and go home.
4. **Records three cameras** (top, left wrist, right wrist) plus 14 actions and 14 joint states per frame, at 30 frames per second.
5. **Checks success automatically** by measuring where the moved edge landed.
6. **Packages the episodes** as a LeRobot v3.0 dataset, with the five steps of every fold labelled.

Each episode changes the towel's position, its colour and the lighting.

![Three variations](media/variations.jpg)

## Run it

You need [uv](https://docs.astral.sh/uv/), `git` and `ffmpeg`.

Get the robot model and make a working copy of it:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie models/mujoco_menagerie
git -C models/mujoco_menagerie sparse-checkout set aloha
cp -R models/mujoco_menagerie/aloha scene_towel
```

Generate one episode (about 40 seconds). The last argument is the seed:

```bash
uv run --no-project --python 3.12 --with mujoco --with pillow --with numpy python fold.py scene_towel out/batch/ep_001 1
```

Generate 50, four at a time:

```bash
seq 1 50 | xargs -P 4 -I{} sh -c 'uv run --no-project --python 3.12 --with mujoco --with pillow --with numpy python fold.py scene_towel out/batch/ep_$(printf %03d {}) {}'
```

Package them as a LeRobot dataset:

```bash
uv run --no-project --python 3.12 --with pyarrow --with pandas --with numpy python package.py out/batch dataset_towel_fold
```

Confirm the official LeRobot library can load it:

```bash
uv run --no-project --python 3.12 --with 'lerobot[dataset]' python load_check.py dataset_towel_fold
```

## Results from one run of 50 episodes

| Check | Result |
|---|---|
| Episodes that passed the fold check | 50 of 50 |
| Frames | 9,150 (183 per episode, 6.1 s) |
| Missing values | 0 |
| Bad timing gaps | 0 |
| Video frames equal data rows, all three cameras | yes |
| Loads in LeRobot 0.7.1 | yes |
| Idle frames | 1.1% |
| Moved edge to far edge after the fold | 2.48 to 2.55 cm |

The first version of the generator left a one-second pause at the end of every episode. The idle-frame check reported 13.9%, which is the kind of data that teaches a policy to freeze. Shortening the episode brought it to 1.1%.

## Known limits

- **Grasping is a shortcut.** When a gripper closes, the towel points under it are attached to it. The fingers do not pinch the cloth.
- **The towel does not collide with the robot**, only with the table.
- **The two towel layers pass through each other** after the fold. Cloth self-collision is not working yet.
- **The variety is narrow.** Only position (about ±3 cm), colour and lighting change. Every fold is nearly the same motion.
- **It is a towel and one fold**, not a shirt and not a sequence of folds.
- **No policy has been trained on this data.** Whether it helps a robot learn is untested.
- The GIF above is from an early 7-second run with a different camera set.

## Files

| File | Purpose |
|---|---|
| `fold.py` | Builds the scene, runs one fold, saves videos, `episode.csv` and `episode.json` |
| `package.py` | Turns a folder of episodes into a LeRobot v3.0 dataset |
| `load_check.py` | Loads the dataset with the LeRobot library |
| `run_robot.py` | Smallest example: load any Menagerie arm and move it |

## Credits

- Robot model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) by Google DeepMind. It is downloaded by the commands above and is not included here.
- Simulator: [MuJoCo](https://github.com/google-deepmind/mujoco).
- The idea of pinning cloth to the gripper comes from the `kitchen_robot` demo in [vision-demos](https://github.com/jeremyipark/vision-demos) by Jeremy Park.

## License

MIT. See [LICENSE](LICENSE).
