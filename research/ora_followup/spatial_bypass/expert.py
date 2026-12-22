"""Paired FP32 residual actor-critics. No simulator or rollout imports."""
from __future__ import annotations

import inspect
import math

import torch
from torch import nn
import torch.nn.functional as F


D = 512
LOG_STD_INIT = -1.6
LOG_STD_MIN = -3.
LOG_STD_MAX = -.5


class MLPBlock(nn.Module):
    def __init__(self, gated=False):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 4*D), nn.SiLU(), nn.Linear(4*D, D))
        self.gate = nn.Parameter(torch.full((D,), .1)) if gated else None

    def forward(self, c):
        update = self.net(c)
        return c + (update if self.gate is None else self.gate * update)


class CrossBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, num_heads=8, batch_first=True, dropout=0.)
        self.gate = nn.Parameter(torch.full((D,), .1))

    def forward(self, c, grid):
        query = self.norm(c).unsqueeze(1)
        update, _ = self.attn(query, grid, grid, need_weights=False)
        return c + self.gate * update[:, 0]


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(4096), nn.Linear(4096, D))
        self.camera = nn.Parameter(.02 * torch.randn(3, 1, 1, D))
        self.row = nn.Parameter(.02 * torch.randn(1, 4, 1, D))
        self.col = nn.Parameter(.02 * torch.randn(1, 1, 4, D))
        self.reads = nn.ModuleList([CrossBlock(), CrossBlock()])

    def forward(self, c, grid):
        pos = (self.camera + self.row + self.col).reshape(1, 48, D)
        grid = self.project(grid.float()) + pos
        for layer in self.reads:
            c = layer(c, grid)
        return c


class Expert(nn.Module):
    """The only network input path is h28, base action, measured q, clock, and S-only grid."""
    def __init__(self, arm: str):
        super().__init__()
        assert arm in ("C", "S")
        self.arm = arm
        # Construct all shared modules first, so paired initialization is exact.
        self.last = nn.Sequential(nn.LayerNorm(4096), nn.Linear(4096, D), nn.LayerNorm(D))
        self.action = nn.Linear(100, 256)
        self.proprio = nn.Linear(20, 128)
        self.clock = nn.Linear(18, 128)
        self.mix = nn.Sequential(nn.Linear(1024, D), nn.LayerNorm(D))
        self.trunk = nn.Sequential(MLPBlock(), MLPBlock(), MLPBlock(), nn.LayerNorm(D))
        self.actor = nn.Sequential(nn.Linear(D, 64), nn.SiLU(), nn.Linear(64, 70))
        self.critic = nn.Sequential(nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, 1))
        self.log_std = nn.Parameter(torch.full((5, 14), LOG_STD_INIT))
        for head in (self.actor, self.critic):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.branch = (Spatial() if arm == "S" else
                       nn.Sequential(MLPBlock(gated=True), MLPBlock(gated=True)))

    def forward(self, h, base, q, tau, grid=None):
        n = h.shape[0]
        assert h.shape == (n, 4096) and h.dtype in (torch.float32, torch.bfloat16)
        assert base.shape in ((n, 100), (n, 5, 20)) and q.shape == (n, 20) and tau.shape == (n, 18)
        assert base.dtype == q.dtype == tau.dtype == torch.float32
        c = self.mix(torch.cat((self.last(h.float()), self.action(base.reshape(n, 100)),
                                self.proprio(q), self.clock(tau)), dim=-1))
        if self.arm == "S":
            assert grid.shape == (n, 48, 4096) and grid.dtype in (torch.bfloat16, torch.float32)
            c = self.branch(c, grid)
        else:
            assert grid is None
            c = self.branch(c)
        c = self.trunk(c)
        mu = self.actor(c).reshape(n, 5, 14)
        log_std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).expand_as(mu)
        value = self.critic(c).squeeze(-1)
        assert mu.dtype == log_std.dtype == value.dtype == torch.float32
        return mu, log_std, value


def architecture(model):
    """Describe and check a fresh expert. The two private paths are both trainable."""
    params = {}
    for name, p in model.named_parameters():
        assert p.requires_grad and p.dtype == torch.float32
        stem = name.split(".", 1)[0]
        params[stem] = params.get(stem, 0) + p.numel()
    inputs = list(inspect.signature(model.forward).parameters)
    assert inputs == ["h", "base", "q", "tau", "grid"]
    assert isinstance(model.branch, Spatial) == (model.arm == "S")
    if model.arm == "C":
        inputs.remove("grid")
    assert 12_000_000 <= sum(params.values()) <= 16_000_000
    assert all(torch.count_nonzero(p).item() == 0 for p in model.actor[-1].parameters())
    assert bool((model.log_std == LOG_STD_INIT).all())
    return dict(arm=model.arm, params=sum(params.values()), parameter_breakdown=params,
                inputs=inputs, actor_zero=True, log_std_init=LOG_STD_INIT,
                projection=512, trunk_blocks=3, branch_blocks=2, initial_gate=.1,
                cross_heads=8 if model.arm == "S" else 0, train_dtype="float32")


def log_jacobian(z):
    # log(1 - tanh(z)^2) even if tanh(z) rounds to +1 or -1.
    return 2. * (math.log(2.) - z - F.softplus(-2. * z))


def log_prob(mu, log_std, z):
    """One joint density per action block in tanh coordinates, before SE(3) execution."""
    assert mu.shape == log_std.shape == z.shape and mu.shape[1:] == (5, 14)
    e = (z - mu) * (-log_std).exp()
    lp = -.5 * (e.square() + math.log(2.*math.pi)) - log_std - log_jacobian(z)
    # Accumulate the 70 terms once with extra precision. Network and outputs are FP32.
    return lp.sum(dim=(1, 2), dtype=torch.float64).float()


def entropy_estimate(mu, log_std, noise):
    """Base Gaussian entropy plus a reparameterized estimate of E[log |J|]."""
    z = mu + log_std.exp() * noise
    return (log_std + .5 * (1. + math.log(2.*math.pi)) + log_jacobian(z)).sum(dim=(1, 2))


@torch.no_grad()
def rollout(model, h, base, q, tau, grid, noise):
    mu, log_std, v = model(h, base, q, tau, grid)
    if noise is None:
        z = mu
    else:
        assert noise.shape == mu.shape and noise.dtype == torch.float32
        z = mu + log_std.exp() * noise
    return z.tanh(), z, log_prob(mu, log_std, z), v
