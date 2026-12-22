"""CPU-only cross-fitted probes on frozen Ora / VGGT features from Amax.

Usage: CUDA_VISIBLE_DEVICES="" python -IBu probes.py {bar,cube,mug,tray}
Input matrices are in the exact order of the task's JSONL records. No labels
are used in assigning folds or computing the representation projections.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path("/data1/workspace/gaoyuxuan2/ora-runtime/followup-06-3d-probe")
TASKS = {
    "bar": {"bar_yaw_sincos": 2, "bar_lane_offset_3d": 3, "bar_aligned_cls": 1},
    "cube": {"cube_slot_offset_3d": 3, "cube_nearest_offset_3d": 3, "cube_overhang_cls": 1},
    "mug": {"mug_peg_rel_3d": 3, "mug_threaded_cls": 1},
    "tray": {"ball_tray_offset_2d": 2, "tray_tilt_deg": 1, "tray_dz_mm": 1},
}
SOURCES = ("prop", "vit", "vit_global", "l8_grid", "l8_last", "l16_grid", "l16_last",
           "l28_grid", "l28_last", "vggt3", "vggt1")
MODELS = ("linear", "mlp")
LAMBDAS = (100., 10., 1., .1, .01, .001)
EPOCHS = (3, 8, 18, 36)
MAX_DIM = 256
START = time.monotonic()


def guard():
    if shutil.disk_usage(ROOT).free < 200 * 2**30:
        raise RuntimeError("Disk reserve below 200 GiB")
    if time.time() >= args.deadline:
        raise TimeoutError("CPU probe deadline")


def report(*message):
    print(time.strftime("%F %T"), args.task, int(time.monotonic()-START), *message, flush=True)


def dump_csv(name, rows):
    guard()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out / name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: None if isinstance(v, (float, np.floating)) and not math.isfinite(v) else v
                             for k, v in row.items()})


def angle(x):
    return np.rad2deg(np.arctan2(x[..., 0], x[..., 1])) / 2.


def is_binary(name):
    return name.endswith("_cls")


def labels(rows):
    result, info = {}, []
    for name, width in TASKS[args.task].items():
        y = np.full((len(rows), width), np.nan)
        if name == "bar_aligned_cls":
            theta = np.abs(angle(result["bar_yaw_sincos"]))
            y[theta < 20, 0] = 1.
            y[theta >= 70, 0] = 0.
            for i, row in enumerate(rows):
                if name in row["labels"]:
                    v = row["labels"][name]
                    assert np.isnan(y[i, 0]) if v is None else y[i, 0] == v
        else:
            for i, row in enumerate(rows):
                value = row["labels"].get(name)
                if value is not None:
                    vec = np.asarray(value, dtype=np.float64).reshape(-1)
                    assert vec.size == width and not np.isinf(vec).any(), (name, value)
                    if np.isfinite(vec).all():
                        y[i] = vec
        valid = y[np.isfinite(y).all(axis=1)]
        if is_binary(name):
            assert np.isin(valid, [0, 1]).all()
        if name == "bar_yaw_sincos":
            assert np.allclose(np.linalg.norm(valid, axis=1), 1., atol=1.e-4)
        result[name] = y
        columns = list(enumerate(valid.T))
        if name == "bar_yaw_sincos":
            columns.append(("axial_abs_deg", np.abs(angle(valid))))
        for j, v in columns:
            info.append(dict(task=args.task, label=name, axis=j, n=len(v), excluded=len(rows)-len(v),
                             mean=v.mean() if len(v) else None, variance=v.var(ddof=1) if len(v)>1 else None,
                             sd=v.std(ddof=1) if len(v)>1 else None, minimum=v.min() if len(v) else None,
                             maximum=v.max() if len(v) else None, positive=int(v.sum()) if is_binary(name) else None))
    dump_csv("labels.csv", info)
    return result


def grouped(ids, k):
    """Balanced GroupKFold. Also force the exact number of seeds in each fold."""
    groups, counts = np.unique(seeds[ids], return_counts=True)
    assert len(groups) % k == 0
    held = [[] for _ in range(k)]
    size = np.zeros(k)
    for n, g in sorted(zip(counts, groups), reverse=True):
        j = min((j for j in range(k) if len(held[j]) < len(groups)//k), key=lambda j: (size[j], j))
        held[j].append(g)
        size[j] += n
    splits = []
    for groups in held:
        mask = np.isin(seeds[ids], groups)
        tr, te = ids[~mask], ids[mask]
        assert len(tr) and len(te) and set(seeds[tr]).isdisjoint(seeds[te])
        splits.append((tr, te))
    assert np.array_equal(np.sort(np.concatenate([v for _, v in splits])), np.sort(ids))
    return splits


def load_features(arm, rows):
    if arm == "prop":
        path = ROOT/"features"/args.task/"prop.npy"
        assert path.resolve()==path
        state = np.asarray([r["state"] for r in rows],dtype=np.float32)
        if not path.exists():
            with path.open("xb") as f:
                np.save(f,state,allow_pickle=False)
        x = torch.from_numpy(np.load(path,allow_pickle=False))
        assert np.array_equal(x.numpy(),state)
    else:
        path = ROOT/"features"/args.task/(arm + ".npy")
        assert path.resolve(strict=True) == path
        data = np.load(path, allow_pickle=False, mmap_mode="c")
        if args.history:
            data = data[frame_ids]
        x = torch.from_numpy(data).float()
    assert x.size(0) == len(rows) and x.numel() and torch.isfinite(x).all(), arm
    return x.reshape(len(rows), -1).contiguous()


def align(raw, rows, ids):
    """Check provenance and RGB identity before joining modalities by row."""
    assert len(rows) == len({(r["seed"], r["chunk"]) for r in rows})
    assert all(r["task"] == args.task and len(r["state"]) == 20 for r in rows)
    directory = ROOT/"features"/args.task
    tag = "history" if args.history else "vggt"
    x, y = (json.loads((directory/(k+".json")).read_bytes()) for k in ("ora", tag))
    assert hashlib.sha256(raw).hexdigest() == x["input_sha256"] == y["input_sha256"]
    assert len(x["samples"]) == len(rows) and len(y["samples"]) == len(ids)
    other = {int(r["row"]):r for r in y["samples"]} if args.history else dict(enumerate(y["samples"]))
    assert set(other) == set(ids)
    for idx in ids:
        a, b = x["samples"][idx], other[idx]
        assert a["seed"] == b["seed"] == rows[idx]["seed"]
        assert a["chunk"] == b["chunk"] == rows[idx]["chunk"]
        assert len(a["decoded_sha256"]) == 3 and a["decoded_sha256"] == b["decoded_sha256"]
        if args.history:
            assert b["prior_evictions"] == b["chunk"] >= 9
    report("MATCHED_RGB", len(ids), "ora", tag)


def kernels(x, splits):
    """One standardized Gram matrix per split. Moments include fitting seeds only.

    Per-seed summaries avoid copying hundreds of MB for every inner split.
    A raw feature that is constant on training frames carries zero weight.
    """
    moments = {}
    for g in np.unique(seeds):
        block = x[seeds == g]
        v = block - block[0]
        mu = v.mean(0)
        moments[g] = (len(v), block[0].double()+mu.double(), (v-mu).square().mean(0).double())
    del v, block
    cache = {}
    for key, (tr, _) in splits.items():
        guard()
        stats = [moments[g] for g in np.unique(seeds[tr])]
        mu = sum(n*m for n, m, _ in stats) / len(tr)
        var = sum(n*(v + (m-mu).square()) for n, m, v in stats) / len(tr)
        keep = var > 0
        inv = torch.where(keep, var.rsqrt(), 0.)
        normalized = (x - mu.float()).mul_(inv.float())
        k = normalized @ normalized.T
        del normalized
        k = k.double() / max(1, int(keep.sum()))
        if not torch.isfinite(k).all():
            raise ValueError(f"Nonfinite feature kernel, fold {key}")
        cache[key] = k
    return cache


def project(k, tr, te):
    """Train-only dual PCA. Test rows enter solely through their train dot products."""
    block = k[tr][:, tr]
    cross = k[te][:, tr]
    center = block.mean(0)
    gram = block - center - center[:, None] + center.mean()
    cross = cross - center - cross.mean(1, keepdim=True) + center.mean()
    eig, v = torch.linalg.eigh((gram+gram.T)/2.)
    ok = torch.where(eig > max(1.e-10, float(eig[-1])*1.e-6))[0][-MAX_DIM:]
    if not len(ok):
        return torch.zeros((len(tr), 1), dtype=torch.double), torch.zeros((len(te), 1), dtype=torch.double)
    root, v = eig[ok].sqrt(), v[:, ok]
    scale = math.sqrt(len(tr) / float(eig[ok].sum()))
    x = v * root * scale
    z = (cross @ v) * (scale / root)
    assert torch.isfinite(x).all() and torch.isfinite(z).all()
    return x, z


def logistic(x, z, y):
    """Unweighted Bernoulli log likelihood with unpenalized intercept, Newton + line search."""
    x = torch.cat((x, torch.ones_like(x[:, :1])), 1)
    z = torch.cat((z, torch.ones_like(z[:, :1])), 1)
    w = x.new_zeros((x.size(1),))
    w[-1] = y.mean().logit()
    eye = torch.eye(len(w), dtype=x.dtype)
    eye[-1, -1] = 0
    result = []
    for lam in LAMBDAS:
        def loss(b):
            return F.binary_cross_entropy_with_logits(x @ b, y, reduction="sum") + .5*lam*b[:-1].square().sum()

        for _ in range(30):
            p = (x @ w).sigmoid()
            grad = x.T @ (p-y)
            grad[:-1] += lam*w[:-1]
            if grad.abs().max() < 1.e-7:
                break
            hessian = x.T @ (x*(p*(1-p)).unsqueeze(1)) + lam*eye
            step = torch.linalg.solve(hessian, grad)
            initial = loss(w)
            for _ in range(30):
                if loss(w-step) <= initial - 1.e-4*grad.dot(step):
                    break
                step *= .5
            w -= step
        result.append((z @ w).sigmoid().numpy()[:, None])
    return np.stack(result)


def linear(x, z, y, name):
    """Return one held-out prediction per regularization candidate."""
    keep = np.isfinite(y).all(axis=1)
    x, y = x[keep], torch.from_numpy(y[keep])
    if not len(y):
        return np.full((len(LAMBDAS), len(z), y.size(1)), np.nan)
    if is_binary(name):
        if y.min() == y.max():
            return np.full((len(LAMBDAS), len(z), 1), float(y.mean()))
        return logistic(x, z, y[:, 0])
    center = y.mean(0)
    mu = x.mean(0)
    ev, v = torch.linalg.eigh((x-mu).T @ (x-mu))
    right = v.T @ ((x-mu).T @ (y-center))
    left = (z-mu) @ v
    return torch.stack([center + left @ (right / (ev[:, None]+l)) for l in LAMBDAS]).numpy()


class IndependentMLPs(nn.Module):
    """Batched separate networks. Labels never share parameters or hidden units."""
    def __init__(self, d, count):
        super().__init__()
        self.input = nn.Linear(d, count*256)
        self.norm = nn.LayerNorm(256, elementwise_affine=False)
        self.gain = nn.Parameter(torch.ones(count, 256))
        self.shift = nn.Parameter(torch.zeros(count, 256))
        self.dropout = nn.Dropout(.20)
        self.output = nn.Parameter(torch.empty(count, 256, 3).uniform_(-1/16, 1/16))
        self.bias = nn.Parameter(torch.zeros(count, 1, 3))

    def forward(self, x):
        h = self.norm(self.input(x).view(len(x), -1, 256))
        h = self.dropout(F.gelu(h*self.gain + self.shift))
        return torch.bmm(h.transpose(0, 1), self.output) + self.bias


def mlp(x, z, y, seed):
    """Fit only the shallow probes, using full batches at fixed checkpoint epochs."""
    torch.default_generator.manual_seed(seed)
    net = IndependentMLPs(x.size(1), len(y))
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001, foreach=True)
    scale = x.size(1)**.5
    x, z = x.float()*scale, z.float()*scale
    goal = x.new_zeros((len(y), len(x), 3))
    weight = torch.zeros_like(goal)
    binary = torch.tensor([is_binary(name) for name in y])[:, None, None]
    scales = {}
    result = {name: [] for name in y}
    for i, (name, values) in enumerate(y.items()):
        keep = np.isfinite(values).all(axis=1)
        v = torch.from_numpy(values[keep]).float()
        d = v.size(1)
        if not len(v) or (is_binary(name) and v.min() == v.max()):
            value = float(v.mean()) if len(v) else np.nan
            result[name] = [np.full((len(z), d), value) for _ in EPOCHS]
            continue
        avg, sd = v.mean(0), v.std(0, unbiased=False)
        scales[name] = avg, sd
        goal[i, keep, :d] = v if is_binary(name) else (v-avg)/sd.clamp_min(1.e-8)
        weight[i, keep, :d] = 1. / v.numel()
    for epoch in range(1, max(EPOCHS)+1):
        opt.zero_grad(set_to_none=True)
        pred = net.train()(x)
        terms = torch.where(binary, F.binary_cross_entropy_with_logits(pred, goal, reduction="none"),
                            (pred - goal).square())
        loss = (terms*weight).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite shallow probe loss")
        loss.backward()
        opt.step()
        if epoch in EPOCHS:
            with torch.no_grad():
                test = net.eval()(z)
                for i, (name, values) in enumerate(y.items()):
                    if name not in scales:
                        continue
                    avg, sd = scales[name]
                    v = test[i, :, :values.shape[1]]
                    v = v.sigmoid() if is_binary(name) else avg + sd*v
                    assert torch.isfinite(v).all()
                    result[name].append(v.double().numpy())
    return {name:np.stack(scores) for name, scores in result.items()}


def regression_errors(name, y, pred):
    if name == "bar_yaw_sincos":
        return {"mae_deg": np.abs((angle(pred)-angle(y)+90.) % 180. - 90.)}
    if y.shape[1] == 1:
        unit = "mae_deg" if name.endswith("_deg") else "mae_mm"
        return {unit: np.abs(pred[:, 0]-y[:, 0])}
    errors = {"euclidean_mm": np.linalg.norm(y - pred, axis=1)}
    if name.startswith("cube_"):
        errors["xy_mm"] = np.linalg.norm(y[:, :2] - pred[:, :2], axis=1)
    return errors


def losses(name, y, candidates, groups):
    # The primary selection criterion is physical error, or Bernoulli log loss.
    # A seed with multiple valid frames contributes just one vote.
    rows = []
    mask = np.isfinite(y).all(1) & np.isfinite(candidates).all(axis=(0,2))
    for g in np.unique(groups[mask]):
        take = (groups == g) & mask
        actual = y[take]
        pred = candidates[:, take]
        if is_binary(name):
            p = pred.clip(1.e-7, 1.-1.e-7)
            costs = -(actual*np.log(p) + (1.-actual)*np.log1p(-p)).mean(axis=(1, 2))
        else:
            costs = np.array([next(iter(regression_errors(name, actual, a).values())).mean() for a in pred])
        rows.append(costs)
    return rows


def held_out_scores(name, y, pred):
    if is_binary(name):
        p = pred[:, 0]
        truth = y[:, 0].astype(bool)
        h = p >= .5
        scores = dict(auc=np.nan, accuracy=float(np.mean(h == truth)) if len(y) else np.nan,
                      f1=np.nan, f1_negative=np.nan, balanced_accuracy=np.nan)
        if (~truth).any():
            scores["f1_negative"] = 2.*np.sum(~h & ~truth) / (np.sum(~truth) + np.sum(~h))
        if truth.any():
            scores["f1"] = 2.*np.sum(h & truth) / (np.sum(truth) + np.sum(h))
            if (~truth).any():
                gap = p[truth][:, None] - p[~truth]
                scores["auc"] = (gap > 0).mean() + .5*(gap == 0).mean()
                scores["balanced_accuracy"] = .5*(h[truth].mean()+(~h[~truth]).mean())
        return {key:(v, np.nan) for key, v in scores.items()}
    return {m:(float(e.mean()), float(np.median(e))) if len(e) else (np.nan, np.nan)
            for m, e in regression_errors(name, y, pred).items()}


def avg(x):
    return float(np.mean(x)) if len(x) else np.nan


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else np.nan


def median(x):
    return float(np.median(x)) if len(x) else np.nan


def signflip(diff):
    # There are at most 2**10 configurations, so enumerate every one.
    if not len(diff):
        return np.nan
    signs = np.array(list(itertools.product((-1., 1.), repeat=len(diff))))
    test = np.abs((signs*np.asarray(diff)).mean(1))
    return float(np.mean(test >= abs(avg(diff))-1.e-12))


def comparisons():
    if args.history:
        for layer in ("l8", "l16", "l28"):
            for left, right in (("last", "history"), ("promptless", "history"), ("last", "promptless")):
                yield layer+"_"+left, layer+"_"+right
    else:
        for arm in ("vggt1", "vggt3", "vggt_best", "fusion", "fusion1", "fusion3",
                    "l8_grid", "l16_grid", "l28_grid", "l8_last", "l16_last", "l28_last"):
            yield "vit", arm
        yield "vggt1", "vggt3"
        yield "vit_global", "vit"
        yield "prop", "vit"
        yield "l8_grid", "l28_grid"
        yield "l8_last", "l28_last"


def summarize(targets, predictions, test_fold, subset, prefix):
    summary, per_seed, pairs, deltas = [], [], [], []
    scores = {}
    for (arm, probe, name), pred in predictions.items():
        y = targets[name]
        ok = np.isfinite(y).all(1) & np.isfinite(pred).all(1) & subset
        metadata = dict(task=args.task, arm=arm, probe=probe, label=name)
        grouped_scores = {}
        for seed in range(10):
            ix = ok & (seeds == seed)
            for metric, (score, med) in held_out_scores(name, y[ix], pred[ix]).items():
                per_seed.append(dict(**metadata, metric=metric, seed=seed, fold=test_fold[seed], n_frames=int(ix.sum()),
                                     positive=int(y[ix].sum()) if is_binary(name) else None, score=score, median=med))
                if np.isfinite(score):
                    grouped_scores.setdefault(metric, {})[seed] = (score, med)
        pooled = held_out_scores(name, y[ok], pred[ok])
        for metric, (score, med) in pooled.items():
            g = grouped_scores.get(metric, {})
            vals = [x[0] for x in g.values()]
            summary.append(dict(**metadata, metric=metric, n_seeds=len(vals), n_frames=int(ok.sum()),
                                n_valid=int((np.isfinite(y).all(1)&subset).sum()), mean=avg(vals), sd=sd(vals),
                                median=med if not is_binary(name) else median(vals), pooled=score,
                                median_seed_score=median(vals), positive=int(y[ok].sum()) if is_binary(name) else None))
            scores.setdefault((probe, name, metric), {})[arm] = {s:r[0] for s,r in g.items()}
    for (probe, name, metric), arms in scores.items():
        for ref, arm in comparisons():
            baseline, alt = arms[ref], arms[arm]
            sign = 1. if is_binary(name) else -1.
            change = {g:sign*(alt[g]-baseline[g]) for g in range(10) if g in baseline and g in alt}
            # A second sensitivity analysis flips each held-out fold as a unit.
            by_fold = [[d for g, d in change.items() if test_fold[g]==f] for f in range(5)]
            fold_means = [avg(v) for v in by_fold if v]
            metadata = dict(task=args.task, probe=probe, label=name, metric=metric, ref=ref, arm=arm)
            for g, d in change.items():
                deltas.append(dict(**metadata, seed=g, fold=test_fold[g], baseline=baseline[g], candidate=alt[g],
                                   delta=d))
            diff = list(change.values())
            pairs.append(dict(**metadata, n_seeds=len(diff), delta_mean=avg(diff), delta_sd=sd(diff),
                              delta_median=median(diff), wins=sum(d > 1.e-12 for d in diff),
                              losses=sum(d < -1.e-12 for d in diff), paired_p=signflip(diff),
                              n_folds=len(fold_means), fold_p=signflip(fold_means)))
    dump_csv(prefix+"summary.csv", summary)
    dump_csv(prefix+"seeds.csv", per_seed)
    dump_csv(prefix+"pairs.csv", pairs)
    dump_csv(prefix+"deltas.csv", deltas)


def fit_predict(x, z, targets, train, seed):
    y = {name: values[train] for name, values in targets.items()}
    return dict(linear={n:linear(x,z,v,n) for n,v in y.items()}, mlp=mlp(x,z,y,seed))


def cross_fit(rows, targets):
    outer = grouped(np.arange(len(rows)), 5)
    splits = {}
    test_fold, assignment = {}, []
    for i, (tr,te) in enumerate(outer):
        assert len(np.unique(seeds[tr])) == 8 and len(np.unique(seeds[te])) == 2
        test_fold.update({int(g):i for g in np.unique(seeds[te])})
        for j, (fit, val) in enumerate(grouped(tr, 2)):
            assert set(seeds[te]).isdisjoint(seeds[fit]) and set(seeds[te]).isdisjoint(seeds[val])
            splits[i,j] = fit, val
        splits[i,2] = tr,te
    for (i,j), (tr,te) in splits.items():
        assignment.append(dict(outer=i, inner=j if j!=2 else "refit", n_fit=len(tr), n_held=len(te),
                               fit=sorted(map(int, np.unique(seeds[tr]))), held=sorted(map(int, np.unique(seeds[te])))))
    dump_csv("folds.csv",assignment)
    banks, widths = {}, {}
    if args.history:
        sources = tuple(f"{layer}_{target}" for layer in ("l8","l16","l28")
                        for target in ("last","history","promptless"))
    else:
        sources = SOURCES
    for arm in sources:
        guard()
        x = load_features(arm, rows)
        widths[arm] = x.size(1)
        banks[arm] = kernels(x,splits)
        report("KERNEL",arm,tuple(x.shape))
        del x
    if not args.history:
        for suffix in ("3", "1"):
            # Equivalent to concatenating training-standardized features divided
            # by sqrt(nonconstant width) for each branch, then a single PCA.
            banks["fusion"+suffix] = {s:(banks["vit"][s]+banks["vggt"+suffix][s])*.5 for s in splits}
    torch.set_num_threads(min(3, args.threads))
    cfg = dict(widths=widths,n=len(rows),dim_cap=MAX_DIM,lambdas=LAMBDAS,epochs=EPOCHS,mlp_hidden=256,
               dropout=.20,lr=.002,weight_decay=.001,optimizer="AdamW",initial_seed=7190,
               validation="equal-seed inner MAE or Euclidean error, binary cross entropy for classes",
               standardization="per-coordinate training population std, remove constants, dual PCA, "
                               "normalize average training squared norm to 1, multiply by sqrt(d) for MLP",
               selection="inner folds choose lambda / epoch separately per label, probe and source. "
                         "The lower inner loss of vggt3/vggt1 selects vggt_best and the matching fusion.",
               classification="bar positive <20, negative >=70 deg. Positive when p>=.5. AUROC requires both "
                              "classes in the seed, F1 requires positives. Single-class train uses prior. "
                              "No training labels gives no prediction. n_seeds counts defined seed scores.",
               median="pooled per-frame median error or median seed score for class metrics",
               mean="unweighted mean across valid seeds. sd uses ddof=1. Pooled scores are secondary.",
               pairing="positive delta = improved. Unadjusted two-sided exact sign flips of OOF seed "
                       "differences, with fold-level sensitivity. Overlapping train sets limit inference.")
    with (out/"protocol.json").open("x") as f:
        json.dump(cfg, f, indent=2, allow_nan=False)
    arms = list(banks) + ([] if args.history else ["vggt_best","fusion"])
    predictions = {(arm, probe, name):np.full_like(values,np.nan)
                   for arm in ["mean",*arms] for probe in MODELS for name,values in targets.items()}
    tuning = []
    for i,(tr,te) in enumerate(outer):
        val_scores = {}
        for name, values in targets.items():
            valid = values[tr]
            valid = valid[np.isfinite(valid).all(1)]
            if len(valid):
                for probe in MODELS:
                    predictions["mean",probe,name][te] = valid.mean(0)
        for arm, mats in banks.items():
            inner = {}
            for j in range(2):
                guard()
                fit, val = splits[i,j]
                x, z = project(mats[i,j],fit,val)
                estimates = fit_predict(x,z,targets,fit,7190+3*i+j)
                for probe, output in estimates.items():
                    for name, v in output.items():
                        inner.setdefault((probe,name), []).extend(losses(name, targets[name][val], v, seeds[val]))
            # None of the held-out labels enter this choice or the refit.
            guard()
            x, z = project(mats[i,2],tr,te)
            estimates = fit_predict(x,z,targets,tr,7190+3*i+2)
            for probe, output in estimates.items():
                params = LAMBDAS if probe=="linear" else EPOCHS
                for name, v in output.items():
                    scores = inner[probe,name]
                    loss = np.mean(scores,0) if scores else np.full(len(params), np.inf)
                    idx = int(loss.argmin())
                    val_scores[arm,probe,name] = loss[idx]
                    predictions[arm,probe,name][te] = v[idx]
                    valid = targets[name][tr]
                    valid = valid[np.isfinite(valid).all(1)]
                    tuning.append(dict(task=args.task,arm=arm,probe=probe,label=name,outer=i,
                                       n_labels_fit=len(valid),train_classes=len(np.unique(valid)) if is_binary(name) else None,
                                       n_val_seeds=len(scores),d=x.size(1),option=params[idx],validation=loss[idx]))
        if not args.history:
            for probe in MODELS:
                for name in targets:
                    chosen = min(("vggt3","vggt1"), key=lambda arm: val_scores[arm,probe,name])
                    for dest, source in (("vggt_best",chosen), ("fusion","fusion"+chosen[-1])):
                        predictions[dest,probe,name][te] = predictions[source,probe,name][te]
                        tuning.append(dict(task=args.task,arm=dest,probe=probe,label=name,outer=i,
                                           source=source,validation=val_scores[source,probe,name]))
        report("OUTER",i,"held",sorted(set(map(int,seeds[te]))))
    dump_csv("tuning.csv",tuning)
    frames = []
    for (arm, probe, name), pred in predictions.items():
        for i,row in enumerate(rows):
            frames.append(dict(task=args.task,arm=arm,probe=probe,label=name,frame=int(frame_ids[i]),
                               seed=row["seed"],chunk=row["chunk"],phase=row["phase"],outer=test_fold[row["seed"]],
                               **{f"y_{j}":v for j,v in enumerate(targets[name][i])},
                               **{f"pred_{j}":v for j,v in enumerate(pred[i])}))
    dump_csv("predictions.csv",frames)
    summarize(targets,predictions,test_fold,np.ones(len(rows),dtype=bool),"")
    if args.task=="cube":
        summarize(targets,predictions,test_fold,np.array([r["phase"]=="pre_release" for r in rows]),"pre_release_")
        near = np.array([abs(r["labels"]["cube_signed_margin_mm"])<=4. for r in rows])
        summarize(targets,predictions,test_fold,near,"margin_4mm_")
    # These stratify the same out-of-fold predictions. No extra fitting or selection.
    if not args.history:
        held = np.array([r["labels"]["held"] for r in rows],dtype=bool)
        summarize(targets,predictions,test_fold,held,"held_")
        if args.task=="tray":
            inside = np.array([r["labels"]["ball_inside"] for r in rows],dtype=bool)
            summarize(targets,predictions,test_fold,inside,"inside_")
            summarize(targets,predictions,test_fold,inside & held,"inside_held_")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--deadline", type=float, default=math.inf)
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    assert __debug__ and os.geteuid() and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert ROOT.resolve(strict=True)==ROOT and 1<=args.threads<=8
    guard()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    os.umask(0o077)
    raw = (ROOT/"data"/(args.task+".jsonl")).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    frame_ids = np.arange(len(rows))
    if args.history:
        mask = np.ones(len(rows),dtype=bool)
        for layer in ("l8","l16","l28"):
            for suffix in ("last","history","promptless"):
                matrix = ROOT/"features"/args.task/f"{layer}_{suffix}.npy"
                x = np.load(matrix, allow_pickle=False, mmap_mode="r")
                assert x.shape[0] == len(rows)
                mask &= np.isfinite(x.reshape(len(rows),-1)).all(1)
        frame_ids = frame_ids[mask]
    align(raw, rows, frame_ids)
    rows = [rows[i] for i in frame_ids]
    seeds = np.array([r["seed"] for r in rows],dtype=np.int64)
    assert np.array_equal(np.unique(seeds), np.arange(10)), "Need rows from every seed"
    final = ROOT/"stats"/(args.task+("_history" if args.history else ""))
    assert final.resolve()==final and not final.exists()
    out = final.with_name(f".{final.name}-{time.time_ns()}")
    out.mkdir(parents=True)
    report("SET",len(rows),"frames",np.bincount(seeds).tolist(),"jsonl",hashlib.sha256(raw).hexdigest())
    targets = labels(rows)
    if args.history:
        assert any(len(np.unique(y[np.isfinite(y).all(1)],axis=0))>1 for y in targets.values())
    cross_fit(rows, targets)
    guard()
    with (out/"manifest.json").open("x") as f:
        digest = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.csv")}
        json.dump(dict(raw_sha256=hashlib.sha256(raw).hexdigest(),csv_sha256=digest,
                       duration_s=time.monotonic()-START),f,indent=2)
    assert not final.exists()
    out.rename(final)
    report("DONE",final)
