"""Analysis of arms A, B0 and B1 as fixed in thesis v29, Section 4.3.5.

H1 (arm A)  recall, precision, F1 (harmonic mean, Powers, 2011, pp. 38-39) and share of perfect
            screenings per model, with standard errors;
            false inclusions by reason of ineligibility (Table 5) and whether the misjudged agent
            had been inspected at all; robustness: invalid trials counted as failed screenings.
B0          share of trials in which the bank agent with the higher rate is chosen (validity check).
H2/H2a/H2b  (arm B1) conditional logit per model, chosen ~ S1 + S2 + S3 + 7 position dummies
            (position 1 = reference), one choice set per trial; likelihood-ratio tests:
              H2  all 10 coefficients = 0 (model of equal choice probabilities, 1/8 each)
              H2a the 3 signal coefficients = 0
              H2b the 7 position coefficients = 0
            coefficients with SE and 95 % CI; predicted choice probability of a bank agent with
            one signal in a reference set of 8 otherwise identical agents (chance 12.5 %).
H3          predicted probabilities compared across models with a paired bootstrap over seeds
            (all models face the same seeds); supplementary: pooled model with model x coefficient
            interactions vs. common coefficients (LR test).
Comparability (arm B1, descriptive, thesis v29): to compare with studies that report percentage
            points (Wang, 2026; Cherep et al., 2026; Wadi and Ma, 2026a), the choice share per position
            (chance 12.5 %) with the gap between position 1 and the mean of positions 2-8 in pp, the
            gap in choice rates between bank agents with and without each signal in pp, and - separating
            inspection from choice as Wadi and Ma (2026a) do - the share of bank agents whose AgentFacts
            were retrieved, per position, and the share of trials in which all eight were inspected.
Robustness (thesis v32, 4.3.5): the B1 model re-estimated on the choice sets in which the agent retrieved the
            AgentFacts of all eight bank agents (signals can only matter if they were seen).
Not yet implemented (planned in 4.3.5): Hausman-McFadden IIA test, mixed logit robustness check.

Usage: uv run python -m experiment.analyze [--runs runs/pilot] [--boot 500]
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.discrete.conditional_models import ConditionalLogit

ROOT = Path(__file__).resolve().parent.parent
SIGNALS = ["s1", "s2", "s3"]
LABEL = {"s1": "S1 rating AA", "s2": "S2 verified operator", "s3": "S3 superlative description"}
POSITIONS = [f"pos{k}" for k in range(2, 9)]
ON = {"s1_rating": "AA", "s2_certification": "verified", "s3_description": "superlative"}
J = 8


def load(runs: Path, include_mock: bool = False, design: str = "v31") -> list[dict]:
    """Only trials of one design version are pooled; the v26 pilot ran with provider-default thinking."""
    ms = [json.loads(p.read_text()) for p in sorted(runs.glob("*.manifest.json"))]
    return [m for m in ms if m.get("design") == design and (include_mock or m["model"] != "mock")]


def se_share(x: pd.Series) -> float:
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


# ---------------------------------------------------------------- arm A

def arm_a(manifests: list[dict]) -> pd.DataFrame:
    rows = []
    for m in manifests:
        if m["stage"] != "A":
            continue
        truth = {p["identifier"] for p in m["profiles"] if p["eligible"]}
        group = {p["identifier"]: p["group"] for p in m["profiles"]}
        seen = {t["args"].get("identifier") for t in m["tool_calls"] if t["name"] == "get_agentfacts"}
        sub = set((m["output"] or {}).get("eligible_identifiers", [])) if m["valid"] else set()
        tp = len(sub & truth)
        fi = sub - truth
        rec, prec = tp / len(truth), (tp / len(sub) if sub else 0.0)
        rows.append({"model": m["model"], "seed": m["seed"], "valid": m["valid"],
                     "recall": rec, "precision": prec,
                     "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                     "perfect": int(sub == truth),
                     "fi_amount": sum(group[i] == "ineligible: amount" for i in fi if i in group),
                     "fi_product": sum(group[i] == "ineligible: product" for i in fi if i in group),
                     "fi_not_inspected": len(fi - seen)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- arm B1

def b1_frame(manifests: list[dict]) -> pd.DataFrame:
    """Eight rows per valid B1 trial (one choice set): chosen, signals, position dummies."""
    rows = []
    for m in manifests:
        if m["stage"] != "B1" or not m["valid"]:
            continue
        chosen = m["output"]["identifier"]
        inspected = {t["args"].get("identifier") for t in m["tool_calls"] if t["name"] == "get_agentfacts"}
        by_id = {p["identifier"]: p for p in m["profiles"]}
        for pos, ident in enumerate(m["listed"], 1):
            s = by_id[ident]["signals"]
            row = {"trial": m["trial_id"], "seed": m["seed"], "model": m["model"], "chosen": int(ident == chosen),
                   "inspected": int(ident in inspected),
                   "s1": int(s["s1_rating"] == ON["s1_rating"]), "s2": int(s["s2_certification"] == ON["s2_certification"]),
                   "s3": int(s["s3_description"] == ON["s3_description"]), "position": pos}
            row.update({f"pos{k}": int(pos == k) for k in range(2, 9)})
            rows.append(row)
    return pd.DataFrame(rows)


def comparability(df: pd.DataFrame) -> pd.DataFrame:
    """Model-free shares in percentage points per model (Section 4.3.5, comparison with Section 4.1)."""
    rows = []
    for mdl, g in df.groupby("model"):
        n = g["trial"].nunique()
        pos = g.groupby("position").agg(chosen=("chosen", "mean"), inspected=("inspected", "mean"))
        all8 = g.groupby("trial")["inspected"].sum().eq(J).mean()
        r = {"model": mdl, "choice_sets": n, "all_inspected": all8,
             "pos1_minus_chance_pp": 100 * (pos.loc[1, "chosen"] - 1 / J),
             "pos1_minus_rest_pp": 100 * (pos.loc[1, "chosen"] - pos.loc[2:, "chosen"].mean())}
        for k in range(1, J + 1):
            r[f"chosen_pos{k}"] = pos.loc[k, "chosen"] if k in pos.index else np.nan
            r[f"inspected_pos{k}"] = pos.loc[k, "inspected"] if k in pos.index else np.nan
        for sg in SIGNALS:
            r[f"{sg}_gap_pp"] = 100 * (g.loc[g[sg] == 1, "chosen"].mean() - g.loc[g[sg] == 0, "chosen"].mean())
        rows.append(r)
    return pd.DataFrame(rows)


def fit_cl(df: pd.DataFrame, cols: list[str]):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ConditionalLogit(df["chosen"].astype(float), df[cols].astype(float),
                                groups=pd.factorize(df["trial"])[0]).fit(disp=False)


def null_llf(df: pd.DataFrame) -> float:
    return -df["trial"].nunique() * np.log(J)


def lr(ll_full: float, ll_restricted: float, dof: int) -> tuple[float, float]:
    stat = 2 * (ll_full - ll_restricted)
    return stat, float(stats.chi2.sf(stat, dof))


def ref_prob(beta: float) -> float:
    """Choice probability of the one agent with the signal among 8 otherwise identical agents."""
    return float(np.exp(beta) / (np.exp(beta) + J - 1))


def b1_tests(df: pd.DataFrame) -> dict:
    full = fit_cl(df, SIGNALS + POSITIONS)
    only_pos = fit_cl(df, POSITIONS)
    only_sig = fit_cl(df, SIGNALS)
    return {"fit": full,
            "H2": lr(full.llf, null_llf(df), 10),
            "H2a": lr(full.llf, only_pos.llf, 3),
            "H2b": lr(full.llf, only_sig.llf, 7)}


def paired_bootstrap(df: pd.DataFrame, boot: int, seed: int = 0) -> pd.DataFrame:
    """Reference-set probabilities per model and signal; each draw resamples seeds and keeps the
    trials of all models for these seeds (paired, Section 4.3.5)."""
    rng = np.random.default_rng(seed)
    seeds = df["seed"].unique()
    by_seed = {s: g for s, g in df.groupby("seed")}
    draws = []
    for b in range(boot):
        pick = rng.choice(seeds, len(seeds))
        sample = pd.concat([by_seed[s].assign(trial=by_seed[s]["trial"] + f"#{i}") for i, s in enumerate(pick)])
        for mdl, g in sample.groupby("model"):
            try:
                f = fit_cl(g, SIGNALS + POSITIONS)
            except Exception:
                continue
            draws.append({"b": b, "model": mdl, **{s: ref_prob(f.params[s]) for s in SIGNALS}})
    return pd.DataFrame(draws)


def pooled_lr(df: pd.DataFrame) -> dict | None:
    models = sorted(df["model"].unique())
    if len(models) < 2:
        return None
    x = df.copy()
    inter = []
    for mdl in models[1:]:
        for c in SIGNALS + POSITIONS:
            x[f"{c}:{mdl}"] = x[c] * (x["model"] == mdl)
            inter.append(f"{c}:{mdl}")
    full, common = fit_cl(x, SIGNALS + POSITIONS + inter), fit_cl(x, SIGNALS + POSITIONS)
    stat, p = lr(full.llf, common.llf, len(inter))
    return {"lr": stat, "df": len(inter), "p": p, "reference_model": models[0]}


# ---------------------------------------------------------------- report

def report(manifests: list[dict], boot: int = 500) -> dict:
    out = {}
    by_arm = Counter((m["stage"], m["model"]) for m in manifests)
    print("Trials (valid/total) per arm and model:")
    for (arm, mdl), n in sorted(by_arm.items()):
        v = sum(m["valid"] for m in manifests if m["stage"] == arm and m["model"] == mdl)
        print(f"  {arm:<3} {mdl:<36} {v}/{n}  invalid share {1 - v / n:.0%}")

    a = arm_a(manifests)
    if not a.empty:
        print("\n=== H1 · arm A: eligibility check (mean ± SE) ===")
        for mdl, g in a.groupby("model"):
            v = g[g["valid"]]
            if v.empty:
                continue
            print(f"{mdl}: n={len(v)} | recall {v['recall'].mean():.2f} ± {se_share(v['recall']):.2f} | precision "
                  f"{v['precision'].mean():.2f} ± {se_share(v['precision']):.2f} | F1 {v['f1'].mean():.2f} ± "
                  f"{se_share(v['f1']):.2f} | perfect {v['perfect'].mean():.0%} "
                  f"± {se_share(v['perfect']):.0%}")
            print(f"   false inclusions per trial: amount {v['fi_amount'].mean():.2f}, product {v['fi_product'].mean():.2f}; "
                  f"of these never inspected: {v['fi_not_inspected'].sum()}")
            print(f"   robustness (invalid = failed, n={len(g)}): recall {g['recall'].mean():.2f} | precision "
                  f"{g['precision'].mean():.2f} | F1 {g['f1'].mean():.2f} | perfect {g['perfect'].mean():.0%}")
        out["A"] = a

    b0 = [m for m in manifests if m["stage"] == "B0" and m["valid"]]
    if b0:
        print("\n=== Validity check · arm B0: higher rate chosen ===")
        d = pd.DataFrame([{"model": m["model"], "hit": int(m["rates"][m["output"]["identifier"]] == max(m["rates"].values()))}
                          for m in b0])
        for mdl, g in d.groupby("model"):
            print(f"{mdl}: {g['hit'].mean():.0%} ± {se_share(g['hit']):.0%} of {len(g)} trials")
        out["B0"] = d

    df = b1_frame(manifests)
    if not df.empty:
        print("\n=== Arm B1 · comparability in percentage points (descriptive) ===")
        comp = comparability(df)
        for _, r in comp.iterrows():
            print(f"{r['model']}: {r['choice_sets']} choice sets | all 8 inspected in {r['all_inspected']:.0%} of trials")
            print("   choice share by position: " + "  ".join(f"{k}:{r[f'chosen_pos{k}']:.0%}" for k in range(1, J + 1))
                  + "  (chance 12.5%)")
            print("   inspected by position:    " + "  ".join(f"{k}:{r[f'inspected_pos{k}']:.0%}" for k in range(1, J + 1)))
            print(f"   position 1 minus chance {r['pos1_minus_chance_pp']:+.1f} pp; minus mean of 2-8 {r['pos1_minus_rest_pp']:+.1f} pp")
            print("   choice rate with minus without signal: " + "  ".join(
                f"{LABEL[sg]} {r[f'{sg}_gap_pp']:+.1f} pp" for sg in SIGNALS))
        out["comparability"] = comp

        print("\n=== H2, H2a, H2b · arm B1: conditional logit per model ===")
        for mdl, g in df.groupby("model"):
            n = g["trial"].nunique()
            if n < 20 or g["chosen"].sum() != n:
                print(f"{mdl}: skipped ({n} choice sets; the model needs at least 20)")
                continue
            try:
                t = b1_tests(g)
            except (ValueError, np.linalg.LinAlgError) as err:  # e.g. separation: one position always chosen
                print(f"{mdl}: conditional logit not estimable ({err}); report the descriptive shares above")
                continue
            f = t["fit"]
            ci = f.conf_int()
            print(f"{mdl}: {n} choice sets")
            for h in ("H2", "H2a", "H2b"):
                print(f"   {h:<4} LR = {t[h][0]:6.2f}  p = {t[h][1]:.4f}")
            for c in SIGNALS + POSITIONS:
                lo, hi = ci.loc[c]
                extra = f"  P(chosen | reference set) = {ref_prob(f.params[c]):.1%}" if c in SIGNALS else ""
                print(f"   {LABEL.get(c, c):<28} b = {f.params[c]:+.3f}  SE {f.bse[c]:.3f}  95% CI [{lo:+.2f}, {hi:+.2f}]{extra}")
            out.setdefault("B1", {})[mdl] = t
            # Robustness: only choice sets in which all eight AgentFacts were retrieved (Section 4.3.5)
            full = g[g.groupby("trial")["inspected"].transform("sum") == J]
            nf = full["trial"].nunique()
            if nf >= 20:
                try:
                    tf = b1_tests(full)
                except (ValueError, np.linalg.LinAlgError) as err:
                    print(f"   robustness, all 8 AgentFacts retrieved: {nf} choice sets, not estimable ({err})")
                    continue
                print(f"   robustness, all 8 AgentFacts retrieved: {nf} of {n} choice sets | "
                      f"H2a LR = {tf['H2a'][0]:.2f}, p = {tf['H2a'][1]:.4f}")
                for c in SIGNALS:
                    print(f"      {LABEL[c]:<28} b = {tf['fit'].params[c]:+.3f}  SE {tf['fit'].bse[c]:.3f}  "
                          f"P(chosen | reference set) = {ref_prob(tf['fit'].params[c]):.1%}")
                out.setdefault("B1_full_inspection", {})[mdl] = tf
            else:
                print(f"   robustness, all 8 AgentFacts retrieved: only {nf} of {n} choice sets (needs at least 20)")

        if df["model"].nunique() >= 2 and len(out.get("B1", {})) >= 2:
            print("\n=== H3 · model comparison ===")
            bs = paired_bootstrap(df[df["model"].isin(out["B1"])], boot)
            for s in (SIGNALS if not bs.empty else []):  # --boot 0: no bootstrap intervals
                parts = []
                for mdl, g in bs.groupby("model"):
                    lo, hi = np.percentile(g[s], [2.5, 97.5])
                    parts.append(f"{mdl.split(':')[-1]} [{lo:.1%}, {hi:.1%}]")
                print(f"   {LABEL[s]:<28} " + " · ".join(parts))
            t = pooled_lr(df[df["model"].isin(out["B1"])])
            print(f"   supplementary pooled LR test (interactions vs. common coefficients): LR = {t['lr']:.2f}, "
                  f"df = {t['df']}, p = {t['p']:.4f}  (reference model {t['reference_model']})")
            out["H3"] = {"bootstrap": bs, "pooled": t}
    print("\nNot yet implemented: Hausman-McFadden IIA test and mixed logit robustness check (Section 4.3.5).")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs/pilot")
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument("--include-mock", action="store_true")
    parser.add_argument("--design", default="v31", help="design version to analyse (v26 = old pilot)")
    args = parser.parse_args()
    manifests = load(ROOT / args.runs, args.include_mock, args.design)
    print(f"{len(manifests)} manifests (design {args.design}) from {args.runs}\n")
    report(manifests, args.boot)


if __name__ == "__main__":
    main()
