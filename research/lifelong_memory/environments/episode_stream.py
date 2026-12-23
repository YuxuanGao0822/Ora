"""Ordered ABC bottle trials for the scheduler and simulator, never the policy."""


def make_manifest(
    stream: str, seeds: list[int], conditions: dict[str, float | None], budgets: list[int]
) -> list[dict]:
    """Preserve the configured order so all methods see identical episode histories."""
    rows = []
    for seed in seeds:
        for budget in budgets:
            for condition, friction in conditions.items():
                rows.append(dict(
                    stream=stream, index=len(rows), seed=seed, policy_seed=0,
                    suite="abc_crank", task="put_plastic_bottles_in_bin",
                    bottle_count=4, bottle_variant="bottle_0", randomize_scales=False,
                    condition=condition, friction=friction, budget=budget,
                ))
    return rows
