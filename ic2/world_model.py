"""The frozen latent world model: the deterministic predictor of UA-NWM, inference only.

Adapted from https://github.com/DurYi/UA-NWM (MIT License, Copyright (c) 2026 Zhu Deyi).
Module names follow the original code so that the released checkpoint loads directly.
Shapes: C = 4 context frames, K = 32 latent tokens of width d = 384, N = 196 patches of width D = 768.
"""
import torch
from torch import nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel

CONTEXT = 4                                                    # context frames
UNUSED = ("fuser.resid_head.", "delta_encoder.")               # HEP scorer and training-only teacher of UA-NWM


def mlp(d, act=nn.GELU):
    return nn.Sequential(nn.Linear(d, 4 * d), act(), nn.Identity(), nn.Linear(4 * d, d))


class Encoder(nn.Module):
    """Frozen DINOv3 ViT-B/16; returns the patch tokens."""

    def __init__(self):
        super().__init__()
        self.model = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=768, intermediate_size=3072, num_attention_heads=12,
                                                    num_register_tokens=4))

    def forward(self, images):                                 # [B,3,224,224] -> [B,N,D]
        return self.model(pixel_values=images).last_hidden_state[:, 5:]


class Compressor(nn.Module):
    """Patch features -> K latent tokens."""

    def __init__(self, d, D, K, heads):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(K, d))
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, kdim=D, vdim=D)
        self.norm_q, self.norm_x = nn.LayerNorm(d), nn.LayerNorm(D)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):                                      # [B,N,D] -> [B,K,d]
        q, x = self.norm_q(self.queries.expand(len(x), -1, -1)), self.norm_x(x)
        z = self.attn(q, x, x, need_weights=False)[0]
        return z + self.out(z)


class PredictorBlock(nn.Module):
    """Transformer block conditioned on the action through AdaLN."""

    def __init__(self, d, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.ModuleDict({"net": mlp(d)})
        self.modulation = nn.ModuleDict({"net": nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))})

    def forward(self, x, a, mask):
        s1, b1, g1, s2, b2, g2 = self.modulation["net"](a)[:, None].chunk(6, -1)
        h = self.norm1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + g2 * self.mlp["net"](self.norm2(x) * (1 + s2) + b2)


class Predictor(nn.Module):
    """Latent context and action -> latent change to the next frame."""

    def __init__(self, d, K, heads, depth=6):
        super().__init__()
        self.action_embed = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d))
        self.frame_pos = nn.Parameter(torch.zeros(1, CONTEXT, 1, d))
        self.token_pos = nn.Parameter(torch.zeros(1, 1, K, d))
        self.blocks = nn.ModuleList([PredictorBlock(d, heads) for _ in range(depth)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, d)

    def forward(self, z, action):                              # [B,C,K,d], [B,4] -> [B,K,d]
        K = z.shape[2]
        frame = torch.arange(CONTEXT, device=z.device).repeat_interleave(K)
        x, a = (z + self.frame_pos + self.token_pos).flatten(1, 2), self.action_embed(action)
        for block in self.blocks:
            x = block(x, a, frame[:, None] < frame[None])      # causal over frames
        return self.head(self.norm(x[:, -K:]))


class DeltaDecoder(nn.Module):
    """Current latent and predicted change -> next latent."""

    def __init__(self, d, heads):
        super().__init__()
        self.input_proj = nn.Linear(2 * d, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm, self.output_proj = nn.LayerNorm(d), nn.Linear(d, d)

    def forward(self, z, delta):
        return z + self.output_proj(self.norm(self.blocks(self.input_proj(torch.cat([z, delta], -1)))))


class FuserBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.norm_q, self.norm_kv, self.norm_mlp = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = mlp(d)

    def forward(self, q, z):
        z = self.norm_kv(z)
        q = q + self.cross_attn(self.norm_q(q), z, z, need_weights=False)[0]
        return q + self.mlp(self.norm_mlp(q))


class Fuser(nn.Module):
    """K latent tokens -> dense patch features."""

    def __init__(self, d, D, N, heads):
        super().__init__()
        self.output_queries = nn.Parameter(torch.zeros(N, d))
        self.blocks = nn.ModuleList([FuserBlock(d, heads) for _ in range(2)])
        self.norm, self.out_proj = nn.LayerNorm(d), nn.Linear(d, D)

    def forward(self, z):                                      # [B,K,d] -> [B,N,D]
        q = self.output_queries.expand(len(z), -1, -1)
        for block in self.blocks:
            q = block(q, z)
        return self.out_proj(self.norm(q))


class WorldModel(nn.Module):
    def __init__(self, d=384, D=768, K=32, N=196, heads=6):
        super().__init__()
        self.encoder = Encoder()
        self.compressor = Compressor(d, D, K, heads)
        self.predictor = Predictor(d, K, heads)
        self.delta_decoder = DeltaDecoder(d, heads)
        self.fuser = Fuser(d, D, N, heads)
        self.register_buffer("action_mean", torch.zeros(4), persistent=False)
        self.register_buffer("action_std", torch.ones(4), persistent=False)

    @classmethod
    def load(cls, path, device="cuda"):
        """Load the released UA-NWM checkpoint and freeze it."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls()
        model.load_state_dict({k: v for k, v in ckpt["model"].items() if not k.startswith(UNUSED)})
        model.action_mean.copy_(torch.tensor(ckpt["action_stats"]["mean"]))
        model.action_std.copy_(torch.tensor(ckpt["action_stats"]["std"]))
        return model.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def encode(self, frames):
        """frames [B,C+1,3,224,224]: context frames and goal image -> (context latents [B,C,K,d],
        goal features [B,N,D], current-view features [B,N,D])."""
        b = len(frames)
        x = self.encoder(frames.flatten(0, 1))
        z = self.compressor(x)
        x, z = x.unflatten(0, (b, -1)), z.unflatten(0, (b, -1))
        return z[:, :CONTEXT], x[:, -1], x[:, CONTEXT - 1]

    @torch.no_grad()
    def imagine(self, context, actions):
        """One rollout per trajectory: context latents [B,C,K,d] and actions [B,H,4] -> endpoint features [B,N,D]."""
        actions = (actions - self.action_mean) / self.action_std
        for t in range(actions.shape[1]):
            z = self.delta_decoder(context[:, -1], self.predictor(context, actions[:, t]))
            context = torch.cat([context[:, 1:], z[:, None]], 1)
        return self.fuser(context[:, -1])
