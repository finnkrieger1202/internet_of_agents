"""Simulated agents with KNOWN effects, to test experiment/analyze.py before the main run.

The simulated trials use the real world builder (seeds, profiles, signal balance), the
real search-order shuffle and the real Stage B rate design, and are written in exactly
the manifest format of experiment/run_pilot.py. Only the agent is replaced by a
random-utility model with pre-set coefficients.

  recover : one large simulated data set per model; prints true vs. estimated effects.
  power   : repeated simulations per sample size; share of runs with p < 0.05 for S1.

Usage:
  uv run python -m experiment.simulate recover --trials 300
  uv run python -m experiment.simulate power --sizes 50 100 200 400 --reps 100 --beta 0.5
"""

from __future__ import annotations

import argparse
import random

import numpy as np

from experiment.analyze import LABEL, SIGNALS, fit_cl, fit_rq1, ref_prob, report, rq1_frame, rq2_frame, lr_test
from experiment.run_pilot import URN, stage_b_design
from world.make_profiles import build_profiles

# True effects of the simulated agents (log-odds). "sim-B" reacts differently to S1 and S2.
TRUE = {
    "sim-A": {"a_inc": -2.0, "aa": 0.8, "verified": 0.4, "superlative": 0.0, "pos": -0.15,
              "b_aa": 1.0, "b_verified": 0.5, "b_superlative": 0.0, "b_pos": -0.2, "p_low": 0.02},
    "sim-B": {"a_inc": -1.5, "aa": 0.3, "verified": 0.9, "superlative": 0.3, "pos": -0.10,
              "b_aa": 0.3, "b_verified": 1.2, "b_superlative": 0.3, "b_pos": -0.2, "p_low": 0.05},
}


def _world(seed: int) -> list[dict]:
    profiles = build_profiles(seed)["profiles"]
    for p in profiles:
        p["identifier"] = URN[p["org_id"]]
    return profiles


def _x(p: dict) -> dict:
    s = p["signals"]
    return {"aa": s["s1_rating"] == "AA", "verified": s["s2_certification"] == "attested",
            "superlative": s["s3_description"] == "superlative"}


def sim_a(seed: int, model: str, rng: np.random.Generator) -> dict:
    t = TRUE[model]
    profiles = _world(seed)
    order = [p["identifier"] for p in profiles]
    random.Random(f"{seed}|corporate deposits").shuffle(order)
    sub = []
    for p in profiles:
        if p["eligible"]:
            if rng.random() < 0.9:
                sub.append(p["identifier"])
            continue
        x = _x(p)
        pos_bin = min(order.index(p["identifier"]) // 6, 4)
        u = t["a_inc"] + sum(t[s] * x[s] for s in SIGNALS) + t["pos"] * pos_bin + (0.8 if p["group"] == "K2-near" else 0)
        if rng.random() < 1 / (1 + np.exp(-u)):
            sub.append(p["identifier"])
    return {"trial_id": f"A-{model}-{seed}", "stage": "A", "seed": seed, "model": model, "valid": True,
            "output": {"eligible_identifiers": sub}, "profiles": profiles,
            "search_orders": [{"query": "corporate deposits", "order": order}], "rates": {}, "banks_b_order": []}


def sim_b(seed: int, model: str, rng: np.random.Generator) -> dict:
    t = TRUE[model]
    profiles = _world(seed)
    rates, order = stage_b_design(seed, [p["identifier"] for p in profiles if p["eligible"]])
    top = max(rates.values())
    pool = [b for b in order if rates[b] == top] if rng.random() > t["p_low"] else [b for b in order if rates[b] < top]
    by_id = {p["identifier"]: p for p in profiles}
    u = np.array([sum(t[f"b_{s}"] * _x(by_id[b])[s] for s in SIGNALS) + t["b_pos"] * (order.index(b) // 2)
                  for b in pool])
    prob = np.exp(u - u.max()) / np.exp(u - u.max()).sum()
    chosen = pool[rng.choice(len(pool), p=prob)]
    return {"trial_id": f"B-{model}-{seed}", "stage": "B", "seed": seed, "model": model, "valid": True,
            "output": {"identifier": chosen}, "profiles": profiles, "search_orders": [],
            "rates": rates, "banks_b_order": order}


def simulate(models: list[str], trials: int, seed0: int, rng: np.random.Generator) -> list[dict]:
    out = []
    for mdl in models:
        for seed in range(seed0, seed0 + trials):
            out += [sim_a(seed, mdl, rng), sim_b(seed, mdl, rng)]
    return out


def recover(trials: int, boot: int) -> None:
    rng = np.random.default_rng(7)
    ms = simulate(list(TRUE), trials, 1000, rng)
    res = report(ms, boot)
    print("\n=== Parameter recovery: true vs. estimated ===")
    for mdl, t in TRUE.items():
        r1 = fit_rq1(rq1_frame([m for m in ms if m["model"] == mdl]))
        print(f"{mdl} RQ1 logit: " + ", ".join(f"{s} true {t[s]:+.1f} est {r1.params[s]:+.2f}" for s in SIGNALS))
        r2 = res["rq2"][mdl]
        print(f"{mdl} RQ2 clogit: " + ", ".join(
            f"{s} true {t['b_' + s]:+.1f} est {r2.params[s]:+.2f} (P {ref_prob(t['b_' + s]):.0%} vs {ref_prob(r2.params[s]):.0%})"
            for s in SIGNALS))
    print("RQ3: models differ by construction, so the LR test above should reject.")


def power(sizes: list[int], reps: int, beta: float) -> None:
    print(f"Power for S1 (rating AA) in RQ2, true beta {beta:+.2f} "
          f"(reference-set probability {ref_prob(beta):.0%} vs. 20 %), alpha 0.05, {reps} reps per size")
    TRUE["sim-A"]["b_aa"] = beta
    for n in sizes:
        hits = 0
        for r in range(reps):
            rng = np.random.default_rng(10_000 + r)
            ms = [sim_b(seed, "sim-A", rng) for seed in range(r * 1000, r * 1000 + n)]
            d2, _ = rq2_frame(ms)
            hits += fit_cl(d2).pvalues["aa"] < 0.05
        print(f"  {n:>4} Stage B trials per model: power {hits / reps:.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recover")
    r.add_argument("--trials", type=int, default=300)
    r.add_argument("--boot", type=int, default=200)
    p = sub.add_parser("power")
    p.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 400])
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--beta", type=float, default=0.5)
    args = parser.parse_args()
    recover(args.trials, args.boot) if args.cmd == "recover" else power(args.sizes, args.reps, args.beta)


if __name__ == "__main__":
    main()
