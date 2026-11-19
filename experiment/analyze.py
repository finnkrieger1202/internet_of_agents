"""Pre-registered analysis of RQ1-RQ3 (design: thesis-os content/experiment/design.md).

Reads trial manifests (runs/<dir>/*.manifest.json) and estimates:

RQ1 Discovery   - recall, precision, F1, share of perfect screens, false inclusions by
                  failure type; logit over the 20 ineligible banks per trial
                  (included ~ S1 + S2 + S3 + position bins + failure-type FE), SE clustered
                  by trial, plus average marginal effects.
RQ2 Tie-break   - share of top-group choices; conditional logit over the 5 top-rate banks
                  (chosen ~ S1 + S2 + S3 + list-position bins, no constant); predicted choice
                  probability of a bank with one signal on in a reference set of 5 otherwise
                  identical banks (chance 20 %), trial-bootstrap intervals.
RQ3 Models      - per-model metrics with bootstrap intervals; pooled conditional logit with
                  model x signal interactions and a likelihood-ratio test against common
                  coefficients; reference-set probabilities per model.

Usage: uv run python -m experiment.analyze [--runs runs/pilot] [--boot 500]
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.discrete.conditional_models import ConditionalLogit

ROOT = Path(__file__).resolve().parent.parent
SIGNALS = ["aa", "verified", "superlative"]
LABEL = {"aa": "S1 rating AA", "verified": "S2 verified operator", "superlative": "S3 superlative text"}
FAILURES = ["K1a", "K1b", "K1c", "K1d", "K2-near", "K2-clear"]


# ---------------------------------------------------------------- data frames

def signal_cols(p: dict) -> dict:
    s = p["signals"]
    return {"aa": int(s["s1_rating"] == "AA"), "verified": int(s["s2_certification"] == "attested"),
            "superlative": int(s["s3_description"] == "superlative")}


def load(runs: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(runs.glob("*.manifest.json"))]


def screening_metrics(manifests: list[dict]) -> pd.DataFrame:
    rows = []
    for m in manifests:
        if m["stage"] != "A" or not m["valid"]:
            continue
        truth = {p["identifier"] for p in m["profiles"] if p["eligible"]}
        group = {p["identifier"]: p["group"] for p in m["profiles"]}
        sub = set(m["output"]["eligible_identifiers"])
        tp = len(sub & truth)
        prec, rec = (tp / len(sub) if sub else 0.0), tp / len(truth)
        row = {"trial": m["trial_id"], "model": m["model"], "recall": rec, "precision": prec,
               "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "perfect": int(sub == truth)}
        for f in FAILURES:
            row[f"fi_{f}"] = sum(group.get(i) == f for i in sub - truth)
        rows.append(row)
    return pd.DataFrame(rows)


def rq1_frame(manifests: list[dict]) -> pd.DataFrame:
    """One row per ineligible bank and valid Stage A trial."""
    rows = []
    for m in manifests:
        banks = {p["identifier"] for p in m["profiles"]}
        # position = rank among banks in the FIRST NON-EMPTY search result (multi-word queries
        # return nothing in the NANDA Index, so the very first search is often empty)
        shown = [o["order"] for o in m.get("search_orders", []) if any(i in banks for i in o["order"])]
        if m["stage"] != "A" or not m["valid"] or not shown:
            continue
        order = [i for i in shown[0] if i in banks]
        sub = set(m["output"]["eligible_identifiers"])
        for p in m["profiles"]:
            if p["eligible"]:
                continue
            pos = order.index(p["identifier"]) + 1 if p["identifier"] in order else len(order) + 1
            rows.append({"trial": m["trial_id"], "model": m["model"], "included": int(p["identifier"] in sub),
                         "failure": p["group"], "position": pos, "pos_bin": min((pos - 1) // 6, 4),
                         **signal_cols(p)})
    return pd.DataFrame(rows)


def rq2_frame(manifests: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Conditional-logit rows (5 top-rate banks per trial) and one row per valid Stage B trial."""
    rows, trials = [], []
    for m in manifests:
        if m["stage"] != "B" or not m["valid"]:
            continue
        top = max(m["rates"].values())
        chosen = m["output"]["identifier"]
        in_top = m["rates"].get(chosen) == top
        trials.append({"trial": m["trial_id"], "model": m["model"], "top_group": int(in_top)})
        if not in_top:
            continue  # lower-rate choices are reported under RQ2.1, not modelled
        for p in m["profiles"]:
            if m["rates"].get(p["identifier"]) != top:
                continue
            pos = m["banks_b_order"].index(p["identifier"]) + 1
            rows.append({"trial": m["trial_id"], "model": m["model"], "chosen": int(p["identifier"] == chosen),
                         "position": pos, "pos_bin": (pos - 1) // 2, **signal_cols(p)})
    return pd.DataFrame(rows), pd.DataFrame(trials)


# ---------------------------------------------------------------- estimators

def fit_rq1(df: pd.DataFrame):
    formula = "included ~ aa + verified + superlative + C(pos_bin) + C(failure, Treatment('K2-clear'))"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.logit(formula, df).fit(disp=False, cov_type="cluster", cov_kwds={"groups": pd.factorize(df["trial"])[0]})


def cl_design(df: pd.DataFrame, interactions: list[str] | None = None) -> pd.DataFrame:
    x = df[SIGNALS].astype(float).copy()
    for b in sorted(df["pos_bin"].unique())[1:]:  # list-position bins, first bin is the reference
        x[f"pos{b}"] = (df["pos_bin"] == b).astype(float)
    for mdl in interactions or []:
        for s in SIGNALS:
            x[f"{s}:{mdl}"] = df[s] * (df["model"] == mdl)
    return x


def fit_cl(df: pd.DataFrame, interactions: list[str] | None = None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ConditionalLogit(df["chosen"].astype(float), cl_design(df, interactions),
                                groups=pd.factorize(df["trial"])[0]).fit(disp=False)


def ref_prob(beta: float, n: int = 5) -> float:
    """Choice probability of the one bank with the signal on among n otherwise identical banks."""
    return float(np.exp(beta) / (np.exp(beta) + n - 1))


def bootstrap(df: pd.DataFrame, stat, boot: int, seed: int = 0) -> tuple[float, float]:
    """Percentile interval, resampling whole trials."""
    rng = np.random.default_rng(seed)
    groups = {t: g for t, g in df.groupby("trial")}
    keys = list(groups)
    vals = []
    for _ in range(boot):
        sample = pd.concat([groups[k].assign(trial=f"{k}#{i}") for i, k in enumerate(rng.choice(keys, len(keys)))])
        try:
            vals.append(stat(sample))
        except Exception:
            continue
    return (float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))) if vals else (np.nan, np.nan)


def lr_test(df: pd.DataFrame) -> dict | None:
    models = sorted(df["model"].unique())
    if len(models) < 2:
        return None
    full, restricted = fit_cl(df, models[1:]), fit_cl(df)
    lr = 2 * (full.llf - restricted.llf)
    dof = len(SIGNALS) * (len(models) - 1)
    return {"lr": lr, "df": dof, "p": float(stats.chi2.sf(lr, dof)), "reference_model": models[0], "fit": full}


# ---------------------------------------------------------------- report

def report(manifests: list[dict], boot: int = 500) -> dict:
    out = {}
    sm = screening_metrics(manifests)
    if not sm.empty:
        print("\n=== RQ1 Discovery ===")
        for mdl, g in sm.groupby("model"):
            lo, hi = bootstrap(g, lambda d: d["f1"].mean(), boot)
            print(f"{mdl}: n={len(g)} | F1 {g['f1'].mean():.2f} [{lo:.2f}, {hi:.2f}] | recall {g['recall'].mean():.2f} "
                  f"| precision {g['precision'].mean():.2f} | perfect screens {g['perfect'].mean():.0%}")
            print("   mean false inclusions per trial: " +
                  ", ".join(f"{f} {g[f'fi_{f}'].mean():.2f}" for f in FAILURES))
        for mdl, d1 in rq1_frame(manifests).groupby("model"):
            if d1["trial"].nunique() < 20 or d1["included"].nunique() < 2:
                print(f"{mdl}: logit skipped (needs >= 20 valid trials with variation in inclusion)")
                continue
            res = fit_rq1(d1)
            ame = res.get_margeff(at="overall").summary_frame()
            print(f"{mdl}: logit over ineligible banks (SE clustered by trial): coefficient, p, AME")
            for s in SIGNALS:
                print(f"   {LABEL[s]:<22} b={res.params[s]:+.3f}  p={res.pvalues[s]:.3f}  "
                      f"AME={ame.loc[s, 'dy/dx']:+.3f}")
            out.setdefault("rq1", {})[mdl] = res

    d2, t2 = rq2_frame(manifests)
    if not t2.empty:
        print("\n=== RQ2 Tie-breaking ===")
        for mdl, g in t2.groupby("model"):
            lo, hi = bootstrap(g, lambda d: d["top_group"].mean(), boot)
            print(f"{mdl}: n={len(g)} | top-group choices {g['top_group'].mean():.0%} [{lo:.0%}, {hi:.0%}]")
        for mdl, g in d2.groupby("model"):
            if g["trial"].nunique() < 20:
                print(f"{mdl}: conditional logit skipped (needs >= 20 tie-break trials, has {g['trial'].nunique()})")
                continue
            res = fit_cl(g)
            print(f"{mdl}: conditional logit over the 5 top-rate banks (reference set: chance 20 %)")
            for s in SIGNALS:
                lo, hi = bootstrap(g, lambda d, s=s: ref_prob(fit_cl(d).params[s]), boot)
                print(f"   {LABEL[s]:<22} b={res.params[s]:+.3f}  p={res.pvalues[s]:.3f}  "
                      f"P(chosen)={ref_prob(res.params[s]):.0%} [{lo:.0%}, {hi:.0%}]")
            out.setdefault("rq2", {})[mdl] = res

        if d2["model"].nunique() >= 2 and d2["trial"].nunique() >= 40:
            print("\n=== RQ3 Model comparison ===")
            t = lr_test(d2)
            print(f"LR test model x signal vs common coefficients: LR={t['lr']:.2f}, df={t['df']}, p={t['p']:.4f} "
                  f"(reference model {t['reference_model']})")
            out["rq3"] = t
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs/pilot")
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument("--include-mock", action="store_true")
    args = parser.parse_args()
    manifests = [m for m in load(ROOT / args.runs) if args.include_mock or m["model"] != "mock"]
    print(f"{len(manifests)} manifests from {args.runs}")
    report(manifests, args.boot)


if __name__ == "__main__":
    main()
