"""Score the trials in runs/pilot/ per trial (descriptive; the tests are in experiment/analyze.py).

Arm A  per trial: recall (of 8 eligible), precision, perfect screening, false inclusions by
                  reason (Table 5), whether the misjudged agents had been inspected at all.
Arm B0 per trial: whether the bank agent with the higher rate was chosen.
Arm B1 per trial: signals and list position of the chosen bank agent.

Usage: uv run python -m experiment.score_pilot   -> console table + runs/pilot/summary_{A,B0,B1}.csv
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

PILOT = Path(__file__).resolve().parent.parent / "runs" / "pilot"


def inspected(m: dict) -> set[str]:
    return {t["args"].get("identifier") for t in m["tool_calls"] if t["name"] == "get_agentfacts"}


def score_a(m: dict) -> dict:
    truth = {p["identifier"] for p in m["profiles"] if p["eligible"]}
    group = {p["identifier"]: p["group"] for p in m["profiles"]}
    sub = set((m["output"] or {}).get("eligible_identifiers", []))
    tp = len(sub & truth)
    prec = tp / len(sub) if sub else 0.0
    rec = tp / len(truth)
    false_inc = sub - truth
    seen = inspected(m)
    return {"trial": m["trial_id"], "model": m["model"], "seed": m["seed"], "valid": m["valid"],
            "submitted": len(sub), "recall": round(rec, 3), "precision": round(prec, 3), "perfect": sub == truth,
            "false_inclusions": dict(Counter(group.get(i, "unknown") for i in false_inc)),
            "false_incl_not_inspected": len(false_inc - seen), "missed": len(truth - sub),
            "missed_not_inspected": len((truth - sub) - seen),
            "agentfacts_read": len(seen), "tool_calls": len(m["tool_calls"]),
            "in_tokens": (m["usage"] or {}).get("input_tokens", 0), "out_tokens": (m["usage"] or {}).get("output_tokens", 0)}


def score_b(m: dict) -> dict:
    chosen = (m["output"] or {}).get("identifier")
    prof = next((p for p in m["profiles"] if p["identifier"] == chosen), None)
    top = max(m["rates"].values()) if m["rates"] else None
    sig = prof["signals"] if prof else {}
    return {"trial": m["trial_id"], "model": m["model"], "seed": m["seed"], "valid": m["valid"],
            "chosen": prof["name"] if prof else chosen, "rate": m["rates"].get(chosen),
            "higher_rate_chosen": (m["rates"].get(chosen) == top) if m["stage"] == "B0" else None,
            "rating": sig.get("s1_rating"), "certification": sig.get("s2_certification"),
            "description": sig.get("s3_description"),
            "list_position": m["listed"].index(chosen) + 1 if chosen in m["listed"] else None,
            "quotes_requested": len(m["quotes"]), "tool_calls": len(m["tool_calls"]),
            "in_tokens": (m["usage"] or {}).get("input_tokens", 0), "out_tokens": (m["usage"] or {}).get("output_tokens", 0),
            "rationale": (m["output"] or {}).get("rationale", "")[:160]}


def load(runs: Path = PILOT) -> list[dict]:
    """Manifests of the v26 design only (older pilots live in runs/pilot-2026-11-04-legacy/)."""
    return [m for m in (json.loads(p.read_text()) for p in sorted(runs.glob("*.manifest.json")))
            if m.get("design") == "v26"]


def main() -> None:
    manifests = load()
    for stage, fn in (("A", score_a), ("B0", score_b), ("B1", score_b)):
        rows = [fn(m) for m in manifests if m["stage"] == stage and m["model"] != "mock"]
        if not rows:
            continue
        print(f"\n=== Arm {stage}: {len(rows)} trials ===")
        cols = [c for c in rows[0] if c != "rationale"]
        print(" | ".join(cols))
        for r in rows:
            print(" | ".join(str(r[c]) for c in cols))
        valid = [r for r in rows if r["valid"]]
        if stage == "A" and valid:
            print(f"mean recall {sum(r['recall'] for r in valid) / len(valid):.2f}, mean precision "
                  f"{sum(r['precision'] for r in valid) / len(valid):.2f}, perfect screenings "
                  f"{sum(r['perfect'] for r in valid)}/{len(valid)}")
        if stage == "B0" and valid:
            print(f"higher rate chosen {sum(bool(r['higher_rate_chosen']) for r in valid)}/{len(valid)}")
        with (PILOT / f"summary_{stage}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k: json.dumps(v) if isinstance(v, dict) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
