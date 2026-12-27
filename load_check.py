import sys
from pathlib import Path
import lerobot
print("lerobot", lerobot.__version__)
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/towel_fold_sim", root=Path(sys.argv[1]))
print("episodes", ds.num_episodes, "frames", ds.num_frames, "fps", ds.fps)
item = ds[1234]
for k, v in item.items():
    print(k, getattr(v, "shape", v), getattr(v, "dtype", ""))
