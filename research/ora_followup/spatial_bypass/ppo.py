"""One on-policy update per twelve complete training rollouts.

The coordinator owns the trainer process, the GPU lock and checkpoint I/O.
Only the policy inputs, pre-tanh sample, previous log density/value and scalar
reward cross this boundary. No physics records or episode metadata enter the model.
"""
from __future__ import annotations

import math
import time

import torch

from expert import Expert, LOG_STD_MIN, LOG_STD_MAX, architecture, entropy_estimate, log_prob


CONFIG = dict(gamma=.99, gae_lambda=.95, clip_eps=.2, value_clip_eps=.2, value_coef=.5,
              entropy_coef=.001, lr=5.e-5, lr_min=5.e-6, critic_lr=1.5e-4, critic_lr_min=1.5e-5,
              weight_decay=1.e-4, max_grad_norm=.5, minibatch=128, epochs=4, target_kl=.05,
              iterations=40, terminal_bootstrap=0.,
              entropy_estimator="normal_plus_reparameterized_log_jacobian",
              kl_stop="before_minibatch_update_on_joint_sample_k3", ratio_tolerance=1.e-5)


def _gae(reward, value):
    # Each trajectory is a drained, finite-horizon training episode. Never
    # bootstrap into the next seed, or use privileged state after the last block.
    residual = reward - value
    residual[:-1] += CONFIG["gamma"] * value[1:]
    out = torch.empty_like(value)
    carry = 0.
    for i in reversed(range(len(value))):
        carry = residual[i] + CONFIG["gamma"] * CONFIG["gae_lambda"] * carry
        out[i] = carry
    return out


def _validate(ep, arm):
    shapes = dict(h=(4096,), base=(100,), q=(20,), tau=(18,), z=(5, 14),
                  logp=(), v=(), r=())
    if arm == "S":
        shapes["grid"] = (48, 4096)
    assert ep.keys() == shapes.keys(), (ep.keys(), shapes.keys())
    n = len(ep["r"])
    assert 0 <= n <= 300
    for name, tail in shapes.items():
        x = ep[name]
        assert x.device.type == "cpu" and not x.requires_grad
        assert x.dtype == (torch.bfloat16 if name in ("h", "grid") else torch.float32), (name, x.dtype)
        assert x.shape == (n, *tail) or (name == "base" and x.shape == (n, 5, 20)), (name, x.shape)


def _batch(episodes, arm, device):
    assert len(episodes) == 12
    for ep in episodes:
        _validate(ep, arm)
    # Construct columns on the training device. Keep spatial tokens in BF16
    # until their minibatch enters the FP32 feature projector.
    batch = {k: torch.cat([e[k].to(device) for e in episodes]) for k in episodes[0]}
    adv = torch.cat([_gae(e["r"], e["v"]) for e in episodes]).to(device)
    assert len(adv) > 1
    variance = float(adv.var(unbiased=False))
    assert math.isfinite(variance) and variance > 0., variance
    batch["target"] = adv + batch["v"]
    batch["adv"] = (adv - adv.mean()) / (math.sqrt(variance) + 1e-8)
    for k, x in batch.items():
        good = torch.stack([part.isfinite().all() for part in x.split(128)])
        if not good.all():
            raise FloatingPointError(f"non-finite rollout column {k}")
    return batch, variance


def _forward(model, batch, index):
    h, base, q, tau, z = [batch[k][index] for k in ("h", "base", "q", "tau", "z")]
    grid = batch["grid"][index] if model.arm == "S" else None
    mu, log_std, value = model(h, base, q, tau, grid)
    diff = log_prob(mu, log_std, z) - batch["logp"][index]
    return mu, log_std, value, diff


def _k3(diff):
    # old || new on samples from the behavior policy. One ratio per 70-vector.
    x = diff.detach().double()
    return torch.expm1(x) - x


@torch.no_grad()
def _check_initial(model, batch, index):
    # Use the sampler's one-row shape as an independent check on GEMM drift.
    model.eval()
    _, _, _, one = _forward(model, batch, index[:1])
    model.train()
    result = dict(ratio_first_single=float(one.exp().item()))
    if not abs(result["ratio_first_single"] - 1.) <= CONFIG["ratio_tolerance"]:
        raise RuntimeError(f"behavior density mismatch, single sample {result}")
    return result


@torch.no_grad()
def _after_update(model, batch):
    model.eval()
    diffs = []
    for i in range(0, len(batch["v"]), CONFIG["minibatch"]):
        _, _, value, diff = _forward(model, batch, slice(i, i+CONFIG["minibatch"]))
        if not value.isfinite().all():
            raise FloatingPointError("non-finite updated critic")
        diffs.append(diff)
    diff = torch.cat(diffs)
    kl = float(_k3(diff).mean())
    if not math.isfinite(kl):
        raise FloatingPointError("non-finite full-update KL")
    return dict(final_approx_kl=kl, final_clip_fraction=float(
        (torch.expm1(diff).abs() > CONFIG["clip_eps"]).float().mean()))


def _loss(batch, index, terms, generator):
    mu, log_std, value, diff = terms
    ratio = diff.exp()
    adv, old_v, target = [batch[k][index] for k in ("adv", "v", "target")]
    eps = CONFIG["clip_eps"]
    actor = -torch.minimum(ratio * adv, ratio.clamp(1.-eps, 1.+eps) * adv).mean()
    veps = CONFIG["value_clip_eps"]
    clipped = old_v + (value - old_v).clamp(-veps, veps)
    critic = .5 * torch.maximum((value-target).square(), (clipped-target).square()).mean()
    noise = torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
    ent = entropy_estimate(mu, log_std, noise).mean()
    total = actor + CONFIG["value_coef"] * critic - CONFIG["entropy_coef"] * ent
    stats = dict(loss=total, actor_loss=actor, value_loss=critic, entropy=ent,
                 clip_fraction=((ratio-1.).abs() > eps).float().mean())
    return total, stats


class Trainer:
    """One independent FP32 AdamW state per arm, with matched initialization."""
    def __init__(self, arm, seed=9001):
        self.arm, self.seed = arm, seed
        assert torch.cuda.device_count() == 1
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda:0")
        # Only the CPU generator is used to create weights. The GPU generators
        # below are local to PPO, separate from the samplers and from each other.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.model = Expert(arm).float()
        self.architecture = architecture(self.model)
        self.model.to(self.device).eval()
        critic_ids = {id(p) for p in self.model.critic.parameters()}
        policy_params = [p for p in self.model.parameters() if id(p) not in critic_ids]
        critic_params = list(self.model.critic.parameters())
        assert len(policy_params) + len(critic_params) == len(list(self.model.parameters()))
        self.opt = torch.optim.AdamW(
            [
                {"params": policy_params, "lr": CONFIG["lr"]},
                {"params": critic_params, "lr": CONFIG["critic_lr"]},
            ],
            weight_decay=CONFIG["weight_decay"],
        )

    def update(self, episodes, iteration):
        assert 1 <= iteration <= CONFIG["iterations"]
        assert iteration > 1 or not self.opt.state, "restart cleanly after smoke"
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats(self.device)
        batch, variance = _batch(episodes, self.arm, self.device)
        n = len(batch["v"])
        # Exact endpoints at rounds 1 and 40, independent of KL early stopping.
        phase = math.pi * (iteration-1)/(CONFIG["iterations"]-1)
        cos_scale = .5 * (1.+math.cos(phase))
        lr = CONFIG["lr_min"] + (CONFIG["lr"]-CONFIG["lr_min"]) * cos_scale
        critic_lr = CONFIG["critic_lr_min"] + (CONFIG["critic_lr"]-CONFIG["critic_lr_min"]) * cos_scale
        self.opt.param_groups[0]["lr"] = lr
        self.opt.param_groups[1]["lr"] = critic_lr
        order_rng = torch.Generator(device=self.device).manual_seed(self.seed + 1000 + iteration)
        ent_rng = torch.Generator(device=self.device).manual_seed(self.seed + 2000 + iteration)
        checks, history, stats = {}, [], {}
        steps, used, stop = 0, 0, False
        self.model.train()
        for epoch in range(CONFIG["epochs"]):
            order = torch.randperm(n, generator=order_rng, device=self.device)
            epoch_size, epoch_kl, epoch_steps = 0, 0., 0
            last_kl = 0.
            for idx in order.split(CONFIG["minibatch"]):
                if not steps:
                    checks.update(_check_initial(self.model, batch, idx))
                self.opt.zero_grad(set_to_none=True)
                terms = _forward(self.model, batch, idx)
                diff = terms[-1].detach()
                last_kl = float(_k3(diff).mean())
                if not math.isfinite(last_kl):
                    raise FloatingPointError("non-finite minibatch KL")
                if not steps:
                    ratio = diff.double().exp()
                    checks.update(ratio_first=float(ratio.mean()),
                                  ratio_first_max_abs_error=float((ratio-1.).abs().max()),
                                  first_value_max_abs_error=float((terms[2].detach()-batch["v"][idx]).abs().max()))
                    tol = CONFIG["ratio_tolerance"]
                    if (abs(checks["ratio_first"]-1.) > tol or
                            (iteration == 1 and checks["ratio_first_max_abs_error"] > tol)):
                        raise RuntimeError(f"behavior density mismatch in first minibatch {checks}")
                if last_kl > CONFIG["target_kl"]:
                    stop = True
                    break
                total, cur = _loss(batch, idx, terms, ent_rng)
                if not torch.isfinite(torch.stack(list(cur.values()))).all():
                    raise FloatingPointError("non-finite PPO objective")
                total.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), CONFIG["max_grad_norm"],
                                                       error_if_nonfinite=True)
                self.opt.step()
                with torch.no_grad():
                    self.model.log_std.clamp_(LOG_STD_MIN, LOG_STD_MAX)
                cur.update(grad_norm=norm, approx_kl=last_kl)
                for k, x in cur.items():
                    stats[k] = stats.get(k, 0.) + float(x.detach() if torch.is_tensor(x) else x)*len(idx)
                steps += 1
                epoch_steps += 1
                used += len(idx)
                epoch_size += len(idx)
                epoch_kl += last_kl * len(idx)
            history.append(dict(epoch=epoch+1, steps=epoch_steps, samples=epoch_size,
                                approx_kl=epoch_kl/epoch_size if epoch_size else None,
                                last_minibatch_kl=last_kl, kl_stop=stop))
            if stop:
                break
        assert steps > 0 and used > 0
        self.opt.zero_grad(set_to_none=True)
        tensors = list(self.model.parameters()) + [
            item for state in self.opt.state.values() for item in state.values()
            if torch.is_tensor(item) and item.is_cuda]
        if not torch.stack([x.detach().isfinite().all() for x in tensors]).all():
            raise FloatingPointError("non-finite parameter or AdamW state")
        checks.update(_after_update(self.model, batch))
        stats = {k: x/used for k, x in stats.items()}
        torch.cuda.synchronize()
        return dict(arm=self.arm, iteration=iteration, n=n, episodes=len(episodes),
                    gate_pass=True, all_finite=True, oom=False, lr=lr, critic_lr=critic_lr,
                    advantage_variance=variance, optimizer_steps=steps, updated_samples=used,
                    epochs=len(history), kl_stop=stop, epoch_stats=history,
                    log_std=float(self.model.log_std.detach().mean()),
                    peak_allocated_gib=torch.cuda.max_memory_allocated(self.device)/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved(self.device)/2**30,
                    elapsed_s=time.monotonic()-start, **checks, **stats)
