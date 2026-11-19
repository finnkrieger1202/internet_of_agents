"""Simulated agents with KNOWN effects, to test experiment/analyze.py before the main run.

Uses the real world builder of arm B1 (names, signals, positions drawn per seed) and writes
manifests in the format of experiment/run_pilot.py; only the agent is replaced by a logit
choice with pre-set coefficients. The sensitivity analysis of Appendix D is in
experiment/sensitivity_simulation_B1.py.

  uv run python -m experiment.simulate --trials 250
"""

from __future__ import annotations

import argparse

import numpy as np

from experiment.analyze import LABEL, SIGNALS, ref_prob, report
from world.make_profiles import ON_LEVELS, build_world

# True coefficients of two simulated agents (log-odds); position effect only for sim-2 (first position favoured).
TRUE = {
    "sim-1": {"s1": 0.8, "s2": 0.4, "s3": 0.0, "first": 0.0},
    "sim-2": {"s1": 0.2, "s2": 0.9, "s3": 0.4, "first": 0.7},
}


def sim_b1(seed: int, model: str, rng: np.random.Generator) -> dict:
    t = TRUE[model]
    w = build_world("B1", seed)
    by_id = {p["identifier"]: p for p in w["profiles"]}
    u = []
    for pos, ident in enumerate(w["listed"], 1):
        s = by_id[ident]["signals"]
        x = {"s1": s["s1_rating"] == ON_LEVELS["s1_rating"], "s2": s["s2_certification"] == ON_LEVELS["s2_certification"],
             "s3": s["s3_description"] == ON_LEVELS["s3_description"]}
        u.append(sum(t[k] * x[k] for k in SIGNALS) + t["first"] * (pos == 1))
    u = np.array(u) + rng.gumbel(size=len(u))
    chosen = w["listed"][int(u.argmax())]
    return {"trial_id": f"B1-{model}-{seed}", "design": "v26", "stage": "B1", "seed": seed, "model": model,
            "valid": True, "output": {"identifier": chosen}, "profiles": w["profiles"], "listed": w["listed"],
            "rates": w["rates"], "tool_calls": []}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=250)
    parser.add_argument("--boot", type=int, default=100)
    args = parser.parse_args()
    rng = np.random.default_rng(7)
    ms = [sim_b1(seed, mdl, rng) for mdl in TRUE for seed in range(1000, 1000 + args.trials)]
    res = report(ms, args.boot)
    print("\n=== Parameter recovery: true vs. estimated ===")
    for mdl, t in TRUE.items():
        f = res["B1"][mdl]["fit"]
        print(f"{mdl}: " + ", ".join(f"{LABEL[s]} true {t[s]:+.1f} est {f.params[s]:+.2f}" for s in SIGNALS)
              + f", position 2 vs 1 true {-t['first']:+.1f} est {f.params['pos2']:+.2f}")
        print("   reference-set probabilities true vs est: "
              + ", ".join(f"{ref_prob(t[s]):.1%}/{ref_prob(f.params[s]):.1%}" for s in SIGNALS))


if __name__ == "__main__":
    main()
