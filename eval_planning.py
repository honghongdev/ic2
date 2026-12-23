# 离线规划评估：在 AirGoal-10k 测试集上从直飞出发修正 2 次，输出 ATE / RPE。
# Offline planning on the AirGoal-10k test split: correct a straight flight twice and report ATE / RPE.
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ic2 import Comparator, WorldModel, correct
from ic2.data import HORIZON, AirGoal, ate, rpe

DATA = "data/airgoal10k/test"                   # test split of AirGoal-10k
WORLD_MODEL = "checkpoints/ua-nwm/ua-nwm_best.pt"  # released UA-NWM checkpoint
COMPARATOR = "checkpoints/comparator.pt"        # comparator weights
ITERS = 2                                       # number of corrections K; one rollout each
BATCH = 16                                      # trajectories per batch
WORKERS = 8                                     # image loading processes


def main():
    world_model = WorldModel.load(WORLD_MODEL)
    comparator = Comparator().cuda().eval()
    comparator.load_state_dict(torch.load(COMPARATOR, weights_only=True))
    scores = []
    for frames, gt in tqdm(DataLoader(AirGoal(DATA), batch_size=BATCH, num_workers=WORKERS)):
        straight = torch.zeros(len(gt), HORIZON, 4, device="cuda")
        straight[..., 0] = 1.0                  # one waypoint spacing forward per step
        with torch.autocast("cuda", dtype=torch.bfloat16):
            plan = correct(world_model, comparator, world_model.encode(frames.cuda()), straight, ITERS)
        scores.append(torch.stack([ate(plan.cpu(), gt), rpe(plan.cpu(), gt)], 1))
    scores = torch.cat(scores)
    print(f"{len(scores)} trajectories  ATE {scores[:, 0].mean():.4f}  RPE {scores[:, 1].mean():.4f}")


if __name__ == "__main__":
    main()
