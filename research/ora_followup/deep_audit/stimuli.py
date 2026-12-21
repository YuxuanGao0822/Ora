"""Initial messages only. Private geometry stays outside the native observation."""
import itertools
import json
import re
import importlib.util

import numpy as np
import ground
from design import HERE, ROD, BAG, MIR, LOCK, read


def discrete(t, g, prompt, metrics):
    if t == ROD:
        rods = [o["label"] for o in g["objects"] if o["target_xyz"] is not None]
        assert sum(g["chosen_mm"]) == g["target_mm"] == int(metrics["target_mm"])
        return (f"Use only these rods: {', '.join(rods)}. They total {g['target_mm']} mm. "
                "Leave the other rods alone."), {"rods": rods, "choices":g["feasible_subsets_mm"]}
    assert t == BAG
    table = [(c.strip(),int(w),int(s)) for c,w,s in re.findall(
        r"(?:Item table: |; )([a-zA-Z -]+) cube = weight (\d+), score (\d+)",prompt)]
    assert len(table) == len({i[0] for i in table}) == 6, table
    cap = int(re.search(r"knapsack capacity is (\d+)",prompt,re.I)[1])
    options = [(sum(x[2] for x in group), sum(x[1] for x in group), tuple(x[0] for x in group))
               for n in range(1,len(table)+1) for group in itertools.combinations(table,n)
               if sum(x[1] for x in group) <= cap]
    score = max(o[0] for o in options)
    assert score == metrics["optimum"]
    ties = [o for o in options if o[0] == score]
    _, weight, names = min(ties, key=lambda v:(len(v[2]),v[1],v[2]))
    return (f"The exact optimal choice is {', '.join(names)}. Total weight {weight} <= {cap}, "
            f"total score {score}. Place only these cubes."), dict(table=table,capacity=cap,optimal=ties)


def contrast(a,t,g,adapter):
    from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
    model = adapter.env.model
    stem = ground.GRIDS[t]
    goal = layout.grid_instance(stem,g["seed"],tuple(model.geom("s30a_grid_ans0_col").size)).goal
    cells = np.array([v[:2] for k,v in goal["marker_bodies"].items() if k.startswith("s30a_grid_cell")])
    targets = np.asarray(goal["targets"])
    assert np.allclose(targets, [o["target_xyz"][:2] for o in g["objects"]])
    # For mirror count only the empty answer board, for copy use all visible cells.
    if t == MIR:
        cells = cells[:6] if goal["rule"].endswith(("left","top")) else cells[6:]
    x,y = (sorted(set(cells[:,i]),reverse=True) for i in range(2))
    assert all(tuple(c) in set(map(tuple,cells)) for c in targets)
    if a == "semantic":
        names = "first second third fourth fifth sixth".split()
        text = ["Top-view placement guide. Count on the empty answer board only." if t == MIR
                else "Top-view placement guide. Count on the whole board."]
        for o,(u,v) in zip(g["objects"],targets,strict=True):
            text.append(f"Put the {o['label']} in the {names[x.index(u)]} row from the top, "
                        f"{names[y.index(v)]} cell from the left.")
        return " ".join(text),dict(rows=x,cols=y)
    # Translate all colours by one physical pitch, never wrap, snap or alter a source.
    # Choose the direction with the most visible, unoccupied cells, before looking at behaviour.
    candidates = []
    for axis in (1,0):
        axy = [x,y][axis]
        if len(axy) < 2:
            continue
        pitch = min(np.abs(np.diff(axy)))
        for sign in (-1,1):
            delta = np.eye(2)[axis] * pitch * sign
            shifted = targets + delta
            valid = [bool(np.min(np.linalg.norm(cells-z,axis=1)) < 1e-6 and
                          np.min(np.linalg.norm(goal["clue_cells"]-z,axis=1)) > 1e-6) for z in shifted]
            words, pixels = [], []
            for o,xy in zip(g["objects"],shifted,strict=True):
                point = ground._norm(g["camera"], [*xy,o["target_xyz"][2]],required=False)
                if point is None:
                    break
                words += [ground._wire("point_2d",o["point_2d"],o["label"]+" now"),
                          ground._wire("point_2d",point,o["label"]+" target cell")]
                pixels.append(point)
            guide = "Top-view placement guide. " + " ".join(words)
            if len(pixels) == 3 and len(guide) == len(g["prompt"]):
                candidates.append((sum(valid),guide,dict(delta_xy=delta.tolist(),on_free_cell=valid,
                                   shifted_xy=shifted.tolist(),shifted_2d=pixels)))
    _, msg, info = max(candidates,key=lambda item:item[0])
    return msg, info


def author(prompt):
    spec = importlib.util.spec_from_file_location("first_generation",HERE.parent/"probes_c/serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.authored_plan(prompt)


def prepare(a,t,g,m,adapter):
    info = dict(prompt_extra="", assistant_plan="", reset_trigger="done_or_budget")
    if a in ("reset","reset_diag"):
        import os
        info["reset_trigger"] = os.environ["RESET_TRIGGER"]
        if a == "reset_diag" and t in ground.GRIDS:
            info["colors"] = [o["label"].removesuffix(" cube") for o in g["objects"]]
    elif a in ("macro","combined","pregrasp","prefill"):
        route = "prefill" if a == "prefill" else read(LOCK)["route"]
        info["assistant_plan" if route == "prefill" else "prompt_extra"] = (
            author(g["prompt"]) if route == "prefill" else g["prompt"])
        info["route"] = route
    elif a in ("semantic","shifted"):
        info["prompt_extra"], info["stimulus"] = contrast(a,t,g,adapter)
        info["length_reference"] = g["prompt"]
    elif a == "discrete":
        info["prompt_extra"], info["stimulus"] = discrete(t,g,m["prompt"],m["metrics"])
        assert "point_2d" not in info["prompt_extra"] and "path_2d" not in info["prompt_extra"]
    return info
