# 训练比对网络：先缓存冻结世界模型的编码结果（约 25 GB，只做一次），再训练；产出 val 上最好的权重。
# Train the comparator: cache the features of the frozen world model once (about 25 GB), then train on them.
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ic2 import Comparator, WorldModel
from ic2.comparator import SPACING, apply_correction, endpoint_pose, yaw_matrix
from ic2.data import HORIZON, AirGoal, ate

DATA = Path("data/airgoal10k")                  # AirGoal-10k with train/ and val/
WORLD_MODEL = "checkpoints/ua-nwm/ua-nwm_best.pt"  # released UA-NWM checkpoint, stays frozen
CACHE = Path("outputs/cache")                   # feature cache, about 25 GB
OUTPUT = Path("outputs/comparator.pt")          # best weights on val
WINDOWS = (3, 0, 1, 2)                          # training decision frames; 3 is the evaluation window
STEPS = 25000                                   # optimization steps
B, P = 16, 8                                    # trajectories per step, candidates per trajectory
LR, WEIGHT_DECAY, WARMUP = 3e-4, 0.05, 500      # AdamW with linear warm-up and cosine decay to 2%
W_YAW, W_ATE = 0.5, 0.5                         # loss weights of the heading and the auxiliary log-ATE terms
ON_POLICY = 0.5                                 # share of candidates first corrected by the current comparator
EVAL_EVERY = 1000                               # validation interval in steps
N_VAL = 512                                     # validation trajectories, 4 fixed candidates each
WORKERS = 12                                    # image loading processes
SEED = 0                                        # random seed
FIELDS = ("context", "goal", "current", "actions")


@torch.no_grad()
def load_cache(world_model, split, decision):
    """Memory-mapped features and ground-truth actions of one split and decision frame; built on first use."""
    done = CACHE / f"{split}_{decision}_actions.npy"
    if not done.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        data, maps, k, gt = AirGoal(DATA / split, decision), None, 0, []
        for frames, actions in tqdm(DataLoader(data, batch_size=16, num_workers=WORKERS), desc=f"cache {split} {decision}"):
            feats = [x.float().cpu().numpy().astype(np.float16) for x in world_model.encode(frames.cuda())]
            if maps is None:
                maps = [np.lib.format.open_memmap(CACHE / f"{split}_{decision}_{name}.npy", "w+", np.float16,
                                                  (len(data), *x.shape[1:])) for name, x in zip(FIELDS, feats)]
            for m, x in zip(maps, feats):
                m[k:k + len(x)] = x
            k += len(actions)
            gt.append(actions.numpy())
        for m in maps:
            m.flush()
        np.save(done, np.concatenate(gt))       # written last: its presence marks a complete cache
    return [np.load(CACHE / f"{split}_{decision}_{name}.npy", mmap_mode="r") for name in FIELDS]


def curved_flights(rng, n):
    """Trajectories that turn smoothly from forward to a random direction, as in the CEM sampler of UA-NWM."""
    limit = math.radians(85)
    a, b, speed = rng.normal([0, 0, 1], [limit / 2, limit / 2, 0.15], (n, 3)).T
    theta, phi = np.minimum(np.hypot(a, b), limit)[:, None], np.arctan2(b, a)[:, None]
    u = np.linspace(0, 1, HORIZON)
    turn = theta * (3 * u ** 2 - 2 * u ** 3)
    d = np.stack([np.cos(turn), np.sin(turn) * np.cos(phi), -np.sin(turn) * np.sin(phi)], -1)
    yaw = np.arctan2(d[..., 1], d[..., 0])
    dyaw = (np.diff(yaw, axis=1, prepend=0) + np.pi) % (2 * np.pi) - np.pi
    return np.concatenate([np.clip(speed, 0.05, None)[:, None, None] * d, dyaw[..., None]], -1)


def sample_candidates(gt, per, rng):
    """Ground truth [B,H,4] -> [B*per,H,4]: 40% shifted endpoints, 40% curved flights, 20% per-step noise."""
    gt = np.repeat(gt, per, 0)
    out, kind = gt.copy(), rng.choice(3, size=len(gt), p=[0.4, 0.4, 0.2])
    m = np.where(kind == 0)[0]
    out[m, :, :3] += rng.normal(0, (6, 6, 4), (len(m), 3))[:, None] / (SPACING * HORIZON)       # meters at the endpoint
    out[m, -1, 3] += np.radians(rng.normal(0, 15, len(m)))
    out[m, :, :3] += rng.normal(0, 0.05, (len(m), HORIZON, 3))
    m = np.where(kind == 1)[0]
    out[m] = curved_flights(rng, len(m))
    m = np.where(kind == 2)[0]
    out[m] += np.concatenate([rng.normal(0, 0.15, (len(m), HORIZON, 3)),
                              np.radians(rng.normal(0, 5, (len(m), HORIZON, 1)))], -1)
    return torch.from_numpy(out).float().cuda()


def targets(actions, gt):
    """Least-squares endpoint shift in the endpoint body frame, heading error, and log ATE of each candidate."""
    w = torch.arange(1, HORIZON + 1, device=gt.device) / HORIZON
    shift = (w[:, None] * (gt - actions)[..., :3].cumsum(1)).sum(1) / w.square().sum()
    dp = (yaw_matrix(actions[..., 3].sum(1)).mT @ shift[..., None])[..., 0]
    dyaw = (gt - actions)[..., 3].sum(1)
    return dp, torch.atan2(dyaw.sin(), dyaw.cos()), torch.log(ate(actions, gt) + 0.05)


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    amp = torch.autocast("cuda", dtype=torch.bfloat16)
    world_model = WorldModel.load(WORLD_MODEL)
    with amp:
        train = [load_cache(world_model, "train", s) for s in WINDOWS]
        val = [torch.from_numpy(x[:N_VAL]) for x in load_cache(world_model, "val", 3)]
    val_rng = np.random.default_rng(123)
    val_actions = sample_candidates(val[3].numpy(), 4, val_rng)

    net = Comparator().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * (
        0.02 + 0.49 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS))))

    def compare(context, goal, current, actions):
        with amp:
            return net(goal, world_model.imagine(context, actions), current, endpoint_pose(actions))

    @torch.no_grad()
    def validate():
        """ATE before and after one correction."""
        scores = []
        for i in range(0, N_VAL, 32):
            context, goal, current, gt = (x[i:i + 32].cuda().repeat_interleave(4, 0) for x in val)
            a = val_actions[4 * i:4 * (i + 32)]
            dp, dyaw, _ = compare(context, goal, current, a)
            scores.append(torch.stack([ate(a, gt), ate(apply_correction(a, dp, dyaw), gt)], 1))
        return torch.cat(scores).mean(0).tolist()

    best = math.inf
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    bar = tqdm(range(1, STEPS + 1))
    for step in bar:
        window, index = rng.integers(0, len(WINDOWS), B), rng.choice(len(train[0][3]), B, replace=False)
        context, goal, current, gt = (np.stack([train[w][f][i] for w, i in zip(window, index)]) for f in range(4))
        actions = sample_candidates(gt, P, rng)
        context, goal, current, gt = (torch.from_numpy(x).cuda().repeat_interleave(P, 0) for x in (context, goal, current, gt))
        if step > 1000:                         # on-policy: correct half of the candidates once or twice first
            m = torch.from_numpy(rng.random(len(actions)) < ON_POLICY).cuda()
            for _ in range(rng.integers(1, 3)):
                with torch.no_grad():
                    dp, dyaw, _ = compare(context[m], goal[m], current[m], actions[m])
                    actions[m] = apply_correction(actions[m], dp, dyaw)
        dp, dyaw, log_ate = compare(context, goal, current, actions)
        dp_gt, dyaw_gt, log_ate_gt = targets(actions, gt)
        loss = (F.smooth_l1_loss(dp, dp_gt) + W_YAW * F.smooth_l1_loss(dyaw, dyaw_gt, beta=0.2)
                + W_ATE * F.mse_loss(log_ate, log_ate_gt))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % EVAL_EVERY == 0:
            before, after = validate()
            bar.write(f"step {step}  loss {loss.item():.3f}  val ATE {before:.3f} -> {after:.3f}")
            if after < best:
                best = after
                torch.save(net.state_dict(), OUTPUT)


if __name__ == "__main__":
    main()
