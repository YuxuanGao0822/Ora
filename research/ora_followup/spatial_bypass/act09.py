"""Continuous world-frame deltas relative to the measured EEF anchor."""
import math

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from ora.utils.math_utils import rot6d_to_rotmat, rotmat_to_rot6d
from expert import rollout


RAMP = np.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)[:, None, None]


def compose_se3(base, u):
    assert base.shape == (5, 20) and u.shape == (14,)
    assert np.isfinite(base).all() and np.isfinite(u).all() and np.max(np.abs(u)) <= 1.
    raw = base.astype(np.float64).reshape(10, 10)
    delta = (RAMP * u.astype(np.float64).reshape(1, 2, 7)).reshape(10, 7)
    out = np.empty_like(raw)
    out[:, :3] = raw[:, :3]+.030*delta[:, :3]
    rot = rot6d_to_rotmat(raw[:, 3:9])
    left = Rotation.from_rotvec(.15*delta[:, 3:6]).as_matrix()
    out[:, 3:9] = rotmat_to_rot6d(left @ rot)
    out[:, 9] = np.clip(raw[:, 9]+.05*delta[:, 6], 0., 1.)
    assert np.isfinite(out).all()
    return out.reshape(5, 20).astype(np.float32)


def execute(base, u):
    # The station maps raw 6D columns onto SO(3) itself. For exact zero,
    # retain the native representative to avoid an extra float32 round-trip.
    if not np.any(u):
        return base.copy()
    return compose_se3(base, u)


def identity(base):
    result = compose_se3(base, np.zeros((14,))).reshape(10, 10)
    ref = base.astype(np.float64).reshape(10, 10)
    ref[:, 3:9] = rotmat_to_rot6d(rot6d_to_rotmat(ref[:, 3:9]))
    grip_clip = np.max(np.abs(ref[:, 9]-ref[:, 9].clip(0., 1.)))
    ref[:, 9] = ref[:, 9].clip(0., 1.)
    # Test float32 columns as transmitted, before any subsequent normalization.
    cols = result[:, 3:9].astype(np.float64).reshape(10, 2, 3)
    mat = np.stack([cols[:, 0], cols[:, 1], np.cross(cols[:, 0], cols[:, 1])], axis=-1)
    err = np.max(np.abs(ref-result))
    orth = np.linalg.norm(mat.transpose(0,2,1) @ mat-np.eye(3), ord=np.inf, axis=(-2,-1)).max()
    det = np.max(np.abs(np.linalg.det(mat)-1.))
    assert max(err, orth, det) < 1.e-6, (err, orth, det)
    return dict(zero_error=float(err), orth_inf=float(orth), det_error=float(det),
                grip_canonicalization=float(grip_clip))


def clock(k, seconds):
    assert 0 <= k < 768 and seconds >= 0
    t = seconds/30.
    terms = [k/300., t]
    for b in range(8):
        a = (2**b)*math.pi*t
        terms.extend((math.sin(a), math.cos(a)))
    return terms


@torch.inference_mode()
def decide(model, h, base, q, k, seconds, grid, noise):
    # No dictionary/observation argument: rendering, measured state and the
    # two public clocks are the only sources besides the native action.
    assert (grid is None) == (model.arm == "C")
    fp = lambda a: torch.as_tensor(a, device="cuda", dtype=torch.float32).reshape(1,-1)
    inp = dict(h=h.reshape(1,4096), base=fp(base), q=fp(q), tau=fp(clock(k,seconds)))
    if grid is not None:
        inp["grid"] = grid.unsqueeze(0)
    u, z, lp, v = rollout(model, **inp, **({} if "grid" in inp else {"grid":None}), noise=noise)
    arr = u[0].cpu().numpy()
    assert np.isfinite(arr).all() and torch.isfinite(lp).all() and torch.isfinite(v).all()
    packet = {key:x[0].cpu() for key,x in dict(**inp,z=z,logp=lp,v=v).items()} if noise is not None else None
    return arr, packet
