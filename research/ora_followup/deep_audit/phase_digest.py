"""Post hoc descriptive checks of immutable Base summaries. No policy execution.

Use two (directory, SHA256SUMS digest) pairs from the successful audit logs.
Never use this output for the choice of the spatial interface or eligibility.
"""
from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import csv_file
from contact_tables import summarize_contacts
from design import BASE, DISH, MUG, REVISION, ROD, ROOT, SPLITS, V1, audit, read, sha, verify_host


def verify(name, digest):
    source = ROOT / name
    assert source.resolve().parent == ROOT and source.name == name
    manifest = source / "SHA256SUMS"
    assert sha(manifest) == digest
    files = {}
    for line in manifest.read_text().splitlines():
        expected, rel = line.split("  ", 1)
        file = source / rel
        assert file.resolve().parent == source and file.name == rel
        assert sha(file) == expected and rel not in files
        files[rel] = file
    return files


def placement_rows(records):
    """One row per body, including not manipulated. Last sustained pinch, never best pose."""
    for record in records:
        ep = record["episode"]
        task = ep["task"]
        if task not in V1:
            continue
        bodies = defaultdict(list)
        for i, event in enumerate(record["events"]):
            bodies[event["body"]].append((i, event))
        assert len(bodies) == ep["n_bodies"]
        for name, items in bodies.items():
            idx, last = max(items, key=lambda pair: (pair[1].get("last_pinched") or {}).get("tick", -1))
            row = dict(task=task, seed=ep["seed"], body=name, event=idx, side=last["side"],
                       arm="base", privileged=False, split=ep["split"], success=ep["success"],
                       in_reference=name in ep["targets"], grasps=sum(e["kind"] == "grasp" for _, e in items),
                       category=last["category"], pre_valid=last.get("pre_geometry_ok") is not None,
                       pre_ok=last.get("pre_geometry_ok"), settled_ok=last.get("settled_geometry_ok"),
                       settled_source=last.get("settled_source"), recontact=last.get("recontact") is not None,
                       shared=last.get("shared"), signals=last["signals"], wrist_min_deg=last.get("min_wrist_margin_deg"))
            for short, key in (("grasp", "t_grasp"), ("pre", "t_pre_release"),
                               ("post", "t_post_release_1"), ("settled", "t_settled"), ("end", "terminal")):
                pt = last.get(key) or {}
                for metric in ("chunk", "line", "overhang_mm", "xy_mm", "upright_err_deg", "height_mm",
                               "bottom_gap_mm", "center_in_cell", "in_lane", "aligned_overhang_mm", "axis_err_deg"):
                    row[short+"_"+metric] = pt.get(metric)
                yaw = pt.get("yaw_err_deg")
                row[short+"_abs_yaw_deg"] = abs(yaw) if yaw is not None else None
                row[short+"_held"] = pt.get("held")
            if task != ROD:
                assert row["end_overhang_mm"] is not None
                row["near_end"] = 1 <= row["end_overhang_mm"] <= 4
                if row["pre_valid"]:
                    # A projection can be outside the cell even before actual contact.
                    row["pre_footprint_out"] = row["pre_overhang_mm"] > 1e-6
                    row["pre_aligned_out"] = row["pre_aligned_overhang_mm"] > 1e-6
            yield row


def geometry_summary(rows):
    for task in (*V1, "GRID"):
        for split, seeds in SPLITS.items():
            group = [r for r in rows if r["seed"] in seeds and
                     (r["task"] != ROD if task == "GRID" else r["task"] == task)]
            identity = lambda r: (r["task"], r["seed"])
            scenes = set(map(identity, group))
            assert len(scenes) == len(seeds)*(3 if task == "GRID" else 1)
            for outcome in (None, False, True):
                selected = [r for r in group if outcome is None or r["success"] == outcome]
                covered = set(map(identity, selected))
                v = [r for r in selected if r["pre_valid"]]
                q = dict(task=task, split=split, arm="base", privileged=False,
                         success_group="any" if outcome is None else str(outcome),
                         episodes=len(covered), bodies=len(selected), grasped=sum(r["grasps"] > 0 for r in selected),
                         with_open=sum(r["pre_chunk"] is not None for r in selected),
                         classified_pre=len(v), classified_episodes=len(set(map(identity, v))),
                         pre_bad=sum(not r["pre_ok"] for r in v),
                         pre_ok=sum(r["pre_ok"] for r in v),
                         good_to_bad=sum(r["pre_ok"] and not r["settled_ok"] for r in v),
                         strict_slip=sum(r["category"] == "release_slip_or_drop_signal" for r in v),
                         bad_to_good=sum(not r["pre_ok"] and r["settled_ok"] for r in v),
                         good_to_good=sum(r["pre_ok"] and r["settled_ok"] for r in v),
                         pre_bad_episodes=len({identity(r) for r in v if not r["pre_ok"]}),
                         wrist_under_3=sum(r["wrist_min_deg"] < 3 for r in v))
                if task == ROD:
                    transverse = [r for r in v if r["pre_abs_yaw_deg"] >= 80]
                    q.update(transverse=len(transverse),
                             transverse_at_grasp=sum(r["grasp_abs_yaw_deg"] >= 80 for r in transverse),
                             transverse_at_end=sum(r["end_abs_yaw_deg"] >= 80 for r in transverse),
                             transverse_wrist_under_3=sum(r["wrist_min_deg"] < 3 for r in transverse))
                else:
                    near = [r for r in selected if r["near_end"]]
                    known = [r for r in near if r["pre_valid"]]
                    q.update(pre_wrong_cell=sum(not r["pre_center_in_cell"] for r in v),
                             pre_out=sum(r["pre_footprint_out"] for r in v),
                             pre_out_even_aligned=sum(r["pre_aligned_out"] for r in v),
                             near_end=len(near), near_scenes=len(set(map(identity, near))),
                             near_known=len(known), near_pre_out=sum(r["pre_footprint_out"] for r in known),
                             near_pre_out_even_aligned=sum(r["pre_aligned_out"] for r in known),
                             near_pre_ok=sum(r["pre_ok"] for r in known))
                yield q


def main():
    fd = verify_host()
    assert fd >= 0 and shutil.disk_usage(ROOT).free > 100 << 30
    p1, check1, contacts, check2 = sys.argv[1:]
    physical = verify(p1, check1)
    status = read(physical["status.json"])
    assert status["revision"] == REVISION and status["phase_episodes"] == len(BASE)
    records = read(physical["physical_evidence.json"])
    episodes = [r["episode"] for r in records]
    assert len(episodes) == len(BASE)
    assert {(e["arm"], e["task"], e["seed"]) for e in episodes} == set(BASE)
    assert all(not e["privileged"] and e["available"] for e in episodes)
    extra = read(verify(contacts, check2)["contact_runs.json"])
    assert extra["complete"] and len(extra["files"]) == 20
    key = lambda e: (e["task"], e["seed"], e["success"])
    expected = {key(e) for e in episodes if e["task"] in (DISH, MUG)}
    assert {key(e) for e in extra["files"]} == expected
    assert all(key(e) in expected and not e["privileged"] for e in extra["runs"])
    bodies = list(placement_rows(records))
    tables = summarize_contacts(episodes, extra["runs"])
    tables.update(last_placement=bodies, geometry_counts=list(geometry_summary(bodies)))
    out = ROOT / f"phase-digest-{time.time_ns()}"
    out.mkdir()
    for table, rows in tables.items():
        assert rows and table.isidentifier()
        csv_file(out / (table+".csv"), rows)
    audit.save(out/"digest.json", dict(analysis_commit=os.environ["PROBE_SHA"], revision=REVISION,
               sources={p1:check1, contacts:check2}, tables={k:len(v) for k,v in tables.items()},
               grid_near_end_mm=[1,4], rod_transverse_min_deg=80,
               scope="Post hoc. One last sustained pinch per body. No valid pre if no classified opening. "
                     "Rod pre restricted to in-lane placements. Settled includes marked fallbacks. "
                     "Counts are descriptive, bodies within an episode are dependent."))
    files = {f.name: sha(f) for f in sorted(out.iterdir())}
    with (out/"SHA256SUMS").open("x") as stream:
        for name, digest in files.items():
            print(digest, name, sep="  ", file=stream)
    assert all(sha(out/name) == digest for name,digest in files.items())
    print("DIGEST_DONE", out, sha(out/"SHA256SUMS"))


if __name__ == "__main__":
    main()
