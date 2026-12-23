"""The comparator and the imagine-compare-correct loop.

A trajectory is a sequence of H actions [forward, right, down, yaw] in the body frame of the decision pose
(translations in units of the 5 m waypoint spacing, yaw in radians).
"""
import torch
import torch.nn.functional as F
from torch import nn

SPACING = 5.0                                                  # waypoint spacing in meters


class Comparator(nn.Module):
    """Compares the imagined endpoint with the goal patch by patch and regresses the endpoint correction."""

    def __init__(self, D=768, d=256, layers=4, heads=8, N=196):
        super().__init__()
        self.inp = nn.Linear(3 * D, d)                         # goal, imagined endpoint, current view
        self.pos = nn.Parameter(torch.randn(1, N, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pose = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 5)

    def forward(self, goal, imagined, current, pose):
        """Features [B,N,D] and endpoint pose [B,5] -> position correction [B,3] in the endpoint body frame
        (units of SPACING), heading correction [B] (radians), log ATE [B] (auxiliary, not used for planning)."""
        x = torch.cat([F.normalize(f.float(), dim=-1) for f in (goal, imagined, current)], -1)
        token = self.cls + self.pose(pose)[:, None]
        out = self.head(self.norm(self.enc(torch.cat([token, self.inp(x) + self.pos], 1))[:, 0])).float()
        return out[:, :3], out[:, 3], out[:, 4]


def yaw_matrix(yaw):
    """[B] -> [B,3,3] mapping body-frame column vectors to the decision frame."""
    c, s, o, i = yaw.cos(), yaw.sin(), torch.zeros_like(yaw), torch.ones_like(yaw)
    return torch.stack([c, -s, o, s, c, o, o, o, i], -1).unflatten(-1, (3, 3))


def endpoint_pose(actions):
    """Endpoint pose features [B,5]: position divided by the horizon, sin and cos of the heading."""
    p, yaw = actions[..., :3].sum(1), actions[..., 3].sum(1)
    return torch.cat([p / actions.shape[1], yaw.sin()[:, None], yaw.cos()[:, None]], 1)


def apply_correction(actions, dp, dyaw, spread_yaw=False):
    """Move the endpoint by dp (its body frame) and spread the shift evenly over the H steps.
    The heading correction goes to the last step, or is spread as well when only the first step is executed."""
    H = actions.shape[1]
    shift = (yaw_matrix(actions[..., 3].sum(1)) @ dp[..., None])[..., 0]
    out = actions.clone()
    out[..., :3] += shift[:, None] / H
    if spread_yaw:
        out[..., 3] += dyaw[:, None] / H
    else:
        out[:, -1, 3] += dyaw
    return out


@torch.no_grad()
def correct(world_model, comparator, encoded, actions, iters=2, spread_yaw=False):
    """Imagine the endpoint, compare it with the goal, correct the trajectory; one rollout per iteration."""
    context, goal, current = encoded
    for _ in range(iters):
        imagined = world_model.imagine(context, actions)
        dp, dyaw, _ = comparator(goal, imagined, current, endpoint_pose(actions))
        actions = apply_correction(actions, dp, dyaw, spread_yaw)
    return actions
