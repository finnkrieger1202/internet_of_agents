"""Supplementary tests for arm B1 (thesis v35, Sections 4.4.2 and 4.4.3).

1. Exact binomial tests that do not rely on the logit model or on asymptotic chi-square distributions.
   Each signal is assigned to each bank agent independently with probability 0.5, independently of the position
   (Section 4.3.1). If the choice does not depend on a signal, the chosen bank agent therefore carries that signal
   with probability exactly 0.5, whatever rule the agent uses otherwise. H0: share of chosen agents with signal = 0.5.
   For the position: if the choice does not depend on the position, the first-listed agent is chosen with
   probability 1/8, since the order is a random permutation. H0: share of choices at position 1 = 0.125.
2. Paired bootstrap of differences between models (H3): each draw resamples seeds and keeps the trials of all
   models for these seeds; for each pair of models the difference in
     - the predicted probability in the reference set (only for models without separation),
     - the difference in choice rates with minus without each signal (percentage points),
     - the choice share of position 1,
   with 95% percentile intervals.

Usage: uv run python -m experiment.paired_tests --runs <path to runs/main> [--boot 500]
"""

from __future__ import annotations

import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiment.analyze import J, LABEL, POSITIONS, ROOT, SIGNALS, b1_frame, fit_cl, load, ref_prob

SEP_SE = 10.0


def shares(g: pd.DataFrame) -> dict:
    ch = g[g["chosen"] == 1]
    out = {f"gap_{s}": 100 * (g.loc[g[s] == 1, "chosen"].mean() - g.loc[g[s] == 0, "chosen"].mean()) for s in SIGNALS}
    out["pos1"] = 100 * (ch["position"] == 1).mean()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs/main"))
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--design", default="v31")
    a = ap.parse_args()
    df = b1_frame(load(Path(a.runs), design=a.design))
    models = sorted(df["model"].unique())

    print("=== Exact binomial tests (chosen agent carries signal; H0 share = 0.5; position 1: H0 = 0.125) ===")
    for mdl in models:
        ch = df[(df["model"] == mdl) & (df["chosen"] == 1)]
        n = len(ch)
        parts = []
        for s in SIGNALS:
            k = int(ch[s].sum())
            p = stats.binomtest(k, n, 0.5).pvalue
            parts.append(f"{s} {k}/{n} = {k / n:.1%} p = {p:.2g}")
        k1 = int((ch["position"] == 1).sum())
        parts.append(f"pos1 {k1}/{n} = {k1 / n:.1%} p = {stats.binomtest(k1, n, 1 / J).pvalue:.2g}")
        print(f"{mdl.split(':')[-1]}: " + " | ".join(parts))

    no_sep = []
    for mdl in models:
        f = fit_cl(df[df["model"] == mdl], SIGNALS + POSITIONS)
        if not (f.bse[SIGNALS] > SEP_SE).any():
            no_sep.append(mdl)

    rng = np.random.default_rng(0)
    seeds = df["seed"].unique()
    by_seed = {s: g for s, g in df.groupby("seed")}
    draws = []
    for b in range(a.boot):
        pick = rng.choice(seeds, len(seeds))
        sample = pd.concat([by_seed[s].assign(trial=by_seed[s]["trial"] + f"#{i}") for i, s in enumerate(pick)])
        row = {"b": b}
        for mdl, g in sample.groupby("model"):
            for k, v in shares(g).items():
                row[f"{mdl}|{k}"] = v
            if mdl in no_sep:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        f = fit_cl(g, SIGNALS + POSITIONS)
                    sep = bool((f.bse[SIGNALS] > SEP_SE).any())
                except (ValueError, np.linalg.LinAlgError):
                    sep = True
                for s in SIGNALS:  # draws with separation are left out, as in analyze.paired_bootstrap
                    row[f"{mdl}|p_{s}"] = np.nan if sep else 100 * ref_prob(f.params[s])
        draws.append(row)
    bs = pd.DataFrame(draws)

    full = {}
    for mdl in models:
        g = df[df["model"] == mdl]
        full.update({f"{mdl}|{k}": v for k, v in shares(g).items()})
        if mdl in no_sep:
            f = fit_cl(g, SIGNALS + POSITIONS)
            full.update({f"{mdl}|p_{s}": 100 * ref_prob(f.params[s]) for s in SIGNALS})

    print(f"\n=== Paired bootstrap of differences between models ({a.boot} draws, 95% percentile intervals, pp) ===")
    keys = [f"p_{s}" for s in SIGNALS] + [f"gap_{s}" for s in SIGNALS] + ["pos1"]
    for m1, m2 in itertools.combinations(models, 2):
        print(f"{m1.split(':')[-1]} minus {m2.split(':')[-1]}:")
        for k in keys:
            c1, c2 = f"{m1}|{k}", f"{m2}|{k}"
            if c1 not in bs or c2 not in bs:
                continue
            diff = (bs[c1] - bs[c2]).dropna()
            lo, hi = np.percentile(diff, [2.5, 97.5])
            label = ("pred. prob. " + LABEL[k[2:]]) if k.startswith("p_") else (
                ("gap " + LABEL[k[4:]]) if k.startswith("gap_") else "choice share position 1")
            flag = "excludes 0" if lo > 0 or hi < 0 else "includes 0"
            print(f"   {label:<42} {full[c1] - full[c2]:+6.1f}  [{lo:+6.1f}, {hi:+6.1f}]  {flag}  (draws used: {len(diff)})")


if __name__ == "__main__":
    main()
