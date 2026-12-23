"""AirGoal-10k trajectories, image preprocessing, and the offline metrics."""
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .comparator import SPACING
from .world_model import CONTEXT

HORIZON = 8                                                    # planned steps; the goal is the last one

preprocess = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class AirGoal(Dataset):
    """Per trajectory: 4 context frames up to frame `decision` (padded with frame 0), the goal frame 8 steps later,
    and the ground-truth actions in between. Decision frame 3 is the evaluation window."""

    def __init__(self, root, decision=3):
        self.dirs = sorted(Path(root).glob("traj_*"))
        self.decision = decision
        assert self.dirs, f"no trajectories under {root}"

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, i):
        with open(self.dirs[i] / "traj_data.pkl", "rb") as f:
            traj = pickle.load(f)
        s = self.decision
        ids = [max(0, j) for j in range(s - CONTEXT + 1, s + 1)] + [s + HORIZON]
        frames = torch.stack([preprocess(Image.open(self.dirs[i] / f"{traj['images'][j]}.jpg").convert("RGB")) for j in ids])
        p = np.asarray(traj["point"], np.float64)[s:s + HORIZON + 1]
        yaw = np.asarray(traj["yaw"], np.float64).reshape(-1)[s:s + HORIZON + 1]
        c, n = np.cos(yaw[0]), np.sin(yaw[0])
        step = np.diff(p, axis=0) @ np.array([[c, -n, 0], [n, c, 0], [0, 0, 1]]) / SPACING
        turn = (np.diff(yaw) + np.pi) % (2 * np.pi) - np.pi
        return frames, torch.tensor(np.column_stack([step, turn]), dtype=torch.float32)


def ate(pred, gt):
    """RMSE of the future waypoints, in units of SPACING. pred, gt: actions [B,H,4] -> [B]."""
    return (pred - gt)[..., :3].cumsum(1).square().sum(-1).mean(-1).sqrt()


def rpe(pred, gt):
    """RMSE of the steps between future waypoints, in units of SPACING."""
    return (pred - gt)[:, 1:, :3].square().sum(-1).mean(-1).sqrt()
