"""Robustness checks of arm B1 announced in thesis Section 4.3.5 (IIA).

1. Hausman-McFadden test (Train, 2009, p. 49): the conditional logit is re-estimated on a subset of the
   alternatives; under IIA, the estimates on the subset do not differ significantly from those on the full
   set. Because the eight bank agents are unlabelled, no single alternative is a natural candidate for
   exclusion. The test is therefore run eight times per model, each time excluding the bank agent at one
   position k = 1..8 from every choice set (choice sets in which that agent was chosen drop out, which is
   consistent under IIA, Train, 2009, p. 49). The statistic compares the three signal coefficients:
       H = (b_sub - b_full)' (V_sub - V_full)^-1 (b_sub - b_full) ~ chi2(3).
2. Mixed logit (Train, 2009, pp. 137-145): normally distributed coefficients for S1, S2 and S3 (mean and
   standard deviation estimated), fixed position coefficients; maximum simulated likelihood with R
   pseudo-random draws, different draws for each choice set (Train, 2009, p. 144). A mixed logit becomes the
   conditional logit if the standard deviations are zero, so a likelihood-ratio test of these three standard
   deviations is a second test of IIA (Train, 2009, p. 50).

Models whose conditional logit shows separation (a signal coefficient with SE > 10) are not re-estimated:
their maximum likelihood estimates do not exist (thesis Section 4.4.2).

Usage: uv run python -m experiment.robustness --runs <path to runs/main> [--draws 1000]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from experiment.analyze import J, LABEL, POSITIONS, ROOT, SIGNALS, b1_frame, fit_cl, load

SEP_SE = 10.0


def separated(fit) -> bool:
    return bool((fit.bse[SIGNALS] > SEP_SE).any())


# ---------------------------------------------------------------- Hausman-McFadden

def hausman_mcfadden(g: pd.DataFrame, full) -> list[dict]:
    out = []
    bf, vf = full.params[SIGNALS].values, full.cov_params().loc[SIGNALS, SIGNALS].values
    for k in range(1, J + 1):
        chosen_k = g.loc[(g["position"] == k) & (g["chosen"] == 1), "trial"].unique()
        sub = g[(g["position"] != k) & (~g["trial"].isin(chosen_k))]
        pos_cols = [f"pos{j}" for j in range(2, J + 1) if j != k]
        if k == 1:  # position 1 removed: position 2 becomes the reference category
            pos_cols = [f"pos{j}" for j in range(3, J + 1)]
        fs = fit_cl(sub, SIGNALS + pos_cols)
        bs, vs = fs.params[SIGNALS].values, fs.cov_params().loc[SIGNALS, SIGNALS].values
        d, dv = bs - bf, vs - vf
        eig = np.linalg.eigvalsh(dv)
        stat = float(d @ np.linalg.pinv(dv) @ d)
        out.append({"excluded_position": k, "choice_sets": sub["trial"].nunique(), "H": stat,
                    "p": float(stats.chi2.sf(stat, 3)) if stat >= 0 else float("nan"),
                    "v_diff_pd": bool(eig.min() > 0),
                    **{f"b_{s}": fs.params[s] for s in SIGNALS}, **{f"se_{s}": fs.bse[s] for s in SIGNALS}})
    return out


# ---------------------------------------------------------------- mixed logit

def arrays(g: pd.DataFrame):
    g = g.sort_values(["trial", "position"])
    n = g["trial"].nunique()
    xs = g[SIGNALS].to_numpy(float).reshape(n, J, 3)
    xp = g[POSITIONS].to_numpy(float).reshape(n, J, len(POSITIONS))
    y = g["chosen"].to_numpy().reshape(n, J).argmax(1)
    return xs, xp, y


def sll(theta, xs, xp, y, z):
    """Simulated log likelihood; z: (N, R, 3) standard-normal draws, one set per choice set."""
    b, s, c = theta[:3], theta[3:6], theta[6:]
    beta = b + s * z                                        # (N, R, 3)
    v = np.einsum("njk,nrk->nrj", xs, beta) + (xp @ c)[:, None, :]
    v -= v.max(-1, keepdims=True)
    p = np.exp(v)
    p /= p.sum(-1, keepdims=True)
    pc = p[np.arange(len(y)), :, y].mean(1)                 # simulated probability of the chosen agent
    return float(np.log(pc).sum())


def num_hessian(f, x, h=1e-4):
    k = len(x)
    hm = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            e_i, e_j = np.eye(k)[i] * h, np.eye(k)[j] * h
            hm[i, j] = hm[j, i] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h * h)
    return hm


def mixed_logit(g: pd.DataFrame, full, draws: int, seed: int = 0) -> dict:
    xs, xp, y = arrays(g)
    z = np.random.default_rng(seed).standard_normal((len(y), draws, 3))
    start = np.r_[full.params[SIGNALS].values, np.full(3, 0.5), full.params[POSITIONS].values]
    neg = lambda t: -sll(t, xs, xp, y, z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = optimize.minimize(neg, start, method="BFGS", options={"maxiter": 2000, "gtol": 1e-5})
    theta = res.x.copy()
    theta[3:6] = np.abs(theta[3:6])                         # the sign of a standard deviation is not identified
    cov = np.linalg.pinv(num_hessian(neg, theta))
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    ll_cl = float(full.llf)
    lr_stat = 2 * (-res.fun - ll_cl)
    return {"converged": bool(res.success), "message": res.message, "sll": -res.fun, "ll_cl": ll_cl,
            "lr": lr_stat, "p": float(stats.chi2.sf(max(lr_stat, 0), 3)),
            "mean": dict(zip(SIGNALS, theta[:3])), "mean_se": dict(zip(SIGNALS, se[:3])),
            "sd": dict(zip(SIGNALS, theta[3:6])), "sd_se": dict(zip(SIGNALS, se[3:6]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs/main"))
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--design", default="v31")
    a = ap.parse_args()
    ms = load(Path(a.runs), design=a.design)
    df = b1_frame(ms)
    print(f"{len(ms)} manifests (design {a.design}); arm B1: {df['trial'].nunique()} choice sets\n")
    for mdl, g in df.groupby("model"):
        full = fit_cl(g, SIGNALS + POSITIONS)
        print(f"=== {mdl} ===")
        if separated(full):
            print("   separation in the conditional logit (signal SE > 10): Hausman-McFadden test and mixed logit "
                  "not estimable\n")
            continue
        print("   Hausman-McFadden test, excluding the bank agent at position k (signal coefficients, df = 3):")
        for r in hausman_mcfadden(g, full):
            print(f"     k={r['excluded_position']}  sets {r['choice_sets']:3d}  H = {r['H']:7.2f}  p = {r['p']:.3f}"
                  f"  V_sub-V_full pos. def.: {r['v_diff_pd']}  "
                  + "  ".join(f"{s} {r['b_' + s]:+.2f} ({r['se_' + s]:.2f})" for s in SIGNALS))
        m = mixed_logit(g, full, a.draws)
        print(f"   mixed logit ({a.draws} draws): converged {m['converged']} | SLL {m['sll']:.2f} vs CL {m['ll_cl']:.2f} | "
              f"LR (3 SDs = 0) = {m['lr']:.2f}, p = {m['p']:.3f}")
        for s in SIGNALS:
            print(f"     {LABEL[s]:<28} mean {m['mean'][s]:+.3f} (SE {m['mean_se'][s]:.3f})  "
                  f"SD {m['sd'][s]:.3f} (SE {m['sd_se'][s]:.3f})  | CL b = {full.params[s]:+.3f}")
        print()


if __name__ == "__main__":
    main()
