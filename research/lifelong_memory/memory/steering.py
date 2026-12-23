"""Project previously retrieved local experiences. The ranker receives only transformed targets."""
import numpy as np

BETA = 8.
GAMMA = 4.
# Fixed calibration from ABC grasp sites to the station's 20-D kinematic encoder.
Z_SHIFT = np.array([0., 0., .010])
SITE_ROT = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def rotation(v):
    first, second = v[..., :3], v[..., 3:6]
    first = first / np.linalg.norm(first, axis=-1, keepdims=True)
    normal = np.cross(first, second)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.stack((first, np.cross(normal, first), normal), axis=-1)


def project(records, object_poses, centers, axes):
    """Station-only geometry bridge; no simulator quantities are used to retrieve records."""
    from ..data.experience_recorder import _frame

    targets = []
    for group, (pose, center, axis) in enumerate(zip(object_poses, centers, axes)):
        origin, local = _frame(pose, center, axis)
        for r in records:
            targets.append(dict(
                group=group, arm=r["arm"], positive=r["positive"], gate=r["gate"],
                point=origin - Z_SHIFT + local.T @ (np.array(r["grasp_mm"])*.001),
                rot=local.T @ np.array(r["grasp_rot"]) @ SITE_ROT.T,
                approach=local.T @ (np.array(r["approach_mm"])*.001),
                lift=local.T @ (np.array(r["lift_mm"])*.001)))
    return targets


class Guide:
    def __init__(self, memories):
        self.memories = memories
        self.closed_steps = [0, 0]

    def goal(self, state, targets):
        """Use only proprioception and distance to a projected goal to schedule branching."""
        choices = []
        for i, hand in enumerate(("left", "right")):
            arm = np.array(state[i*10:(i+1)*10])
            self.closed_steps[i] = self.closed_steps[i] + 1 if arm[9] > .30 else 0
            if self.closed_steps[i] > 4:
                continue
            pool = [t for t in targets if t["arm"] == hand]
            if not pool:
                continue
            # Match a memory of each sign to this hand; do not move towards another object.
            nearest, group = min((np.linalg.norm(t["point"]-arm[:3]), t["group"]) for t in pool)
            pool = [t for t in pool if t["group"] == group]
            if nearest > .115:
                continue
            phase = "lift" if self.closed_steps[i] else ("close" if nearest < .045 else "approach")
            match = dict(arm=i, phase=phase, anchor=arm.tolist())
            for positive, kind in ((True, "pos"), (False, "neg")):
                candidates = [t for t in pool if t["positive"] == positive and
                              np.linalg.norm(t["point"]-arm[:3]) <= nearest+.050]
                if candidates:
                    best = min(candidates, key=lambda t: np.linalg.norm(t["point"]-arm[:3]) + .03*(1-t["gate"]))
                    match[kind] = {k: v.tolist() if isinstance(v, np.ndarray) else v
                                   for k, v in best.items() if k not in ("arm", "positive", "group")}
            if max(match.get(k, {}).get("gate", 0.) for k in ("pos", "neg")) >= .10:
                choices.append((nearest, match))
        return min(choices, key=lambda pair: pair[0])[1] if choices else None


def ranker(goal):
    anchor = np.asarray(goal["anchor"])
    phase = goal["phase"]
    offset = 10 * goal["arm"]

    def rank(actions, logp):
        # Ora emits anchored deltas, not an integrated velocity sequence.
        a = actions[:, :, offset:offset + 10].astype(float)
        final = a[:, -1, :3]
        attitude = rotation(a[:, -1, 3:9]) @ rotation(anchor[3:9])

        def sim(target):
            if target is None:
                return np.zeros(len(logp)), 0.
            displacement = np.array(target["point"]) - anchor[:3]
            desired = np.asarray(target["lift" if phase == "lift" else "approach"])
            if phase == "lift":
                residual = final - desired
            else:
                residual = final - displacement
            scale = .025 if phase != "approach" else .055
            position = np.exp(-.5*np.sum(residual**2, axis=1)/scale**2)
            orientation = (np.einsum("nij,ij->n", attitude, target["rot"]) + 1.) / 4.
            motion = np.exp(-.5*np.sum((a[:, 2, :3]-desired)**2, axis=1)/.025**2)
            return .60*position + .20*orientation + .20*motion, target["gate"]

        pos, p = sim(goal.get("pos"))
        neg, n = sim(goal.get("neg"))
        scores = logp + BETA*p*pos - GAMMA*n*neg
        return scores, dict(phase=phase, arm=goal["arm"], beta=BETA*p, gamma=GAMMA*n,
                            sim_pos=pos.tolist(), sim_neg=neg.tolist())

    return rank
