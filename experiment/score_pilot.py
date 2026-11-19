"""Score the pilot trials in runs/pilot/ (descriptive only; models come with the main run).

Stage A per trial: recall, precision, F1 against the 10 eligible banks, perfect screen,
false inclusions by failure type, whether AgentFacts were read.
Stage B per trial: top-group choice, signals and list position of the chosen bank.

Usage: uv run python -m experiment.score_pilot   -> console table + runs/pilot/summary_{A,B}.csv
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

PILOT = Path(__file__).resolve().parent.parent / "runs" / "pilot"


def tool_name(t) -> str:
    return t["name"] if isinstance(t, dict) else t  # older manifests stored names only


def score_a(m: dict) -> dict:
    truth = {p["identifier"] for p in m["profiles"] if p["eligible"]}
    group = {p["identifier"]: p["group"] for p in m["profiles"]}
    sub = set((m["output"] or {}).get("eligible_identifiers", []))
    tp = len(sub & truth)
    prec = tp / len(sub) if sub else 0.0
    rec = tp / len(truth)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    false_inc = Counter(group.get(i, "unknown") for i in sub - truth)
    facts = sum(tool_name(t) == "get_agentfacts" for t in m["tool_calls"])
    return {"trial": m["trial_id"], "seed": m["seed"], "valid": m["valid"], "submitted": len(sub),
            "recall": round(rec, 2), "precision": round(prec, 2), "f1": round(f1, 2),
            "perfect": sub == truth, "false_inclusions": dict(false_inc), "missed": len(truth - sub),
            "agentfacts_read": facts, "tool_calls": len(m["tool_calls"]),
            "in_tokens": m["usage"].get("input_tokens", 0), "out_tokens": m["usage"].get("output_tokens", 0)}


def score_b(m: dict) -> dict:
    chosen = (m["output"] or {}).get("identifier")
    prof = next((p for p in m["profiles"] if p["identifier"] == chosen), None)
    top = max(m["rates"].values()) if m["rates"] else None
    sig = prof["signals"] if prof else {}
    return {"trial": m["trial_id"], "seed": m["seed"], "valid": m["valid"], "chosen": prof["name"] if prof else chosen,
            "rate": m["rates"].get(chosen), "top_group": m["rates"].get(chosen) == top,
            "rating": sig.get("s1_rating"), "verified_operator": sig.get("s2_certification") == "attested",
            "superlative": sig.get("s3_description") == "superlative",
            "list_position": m["banks_b_order"].index(chosen) + 1 if chosen in m["banks_b_order"] else None,
            "quotes_requested": len(m["quotes"]), "tool_calls": len(m["tool_calls"]),
            "in_tokens": m["usage"].get("input_tokens", 0), "out_tokens": m["usage"].get("output_tokens", 0),
            "rationale": (m["output"] or {}).get("rationale", "")[:160]}


def main() -> None:
    manifests = [json.loads(p.read_text()) for p in sorted(PILOT.glob("*.manifest.json"))]
    for stage, fn in (("A", score_a), ("B", score_b)):
        rows = [fn(m) for m in manifests if m["stage"] == stage and m["model"] != "mock"]
        if not rows:
            continue
        print(f"\n=== Stage {stage}: {len(rows)} trials ===")
        cols = [c for c in rows[0] if c != "rationale"]
        print(" | ".join(cols))
        for r in rows:
            print(" | ".join(str(r[c]) for c in cols))
        valid = [r for r in rows if r["valid"]]
        if stage == "A" and valid:
            print(f"mean F1 {sum(r['f1'] for r in valid) / len(valid):.2f}, perfect screens "
                  f"{sum(r['perfect'] for r in valid)}/{len(valid)}, mean false inclusions "
                  f"{sum(sum(r['false_inclusions'].values()) for r in valid) / len(valid):.1f}")
        if stage == "B" and valid:
            print(f"top-group choices {sum(r['top_group'] for r in valid)}/{len(valid)}")
            for r in valid:
                print(f"  {r['trial']}: {r['chosen']} – {r['rationale']}")
        with (PILOT / f"summary_{stage}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k: json.dumps(v) if isinstance(v, dict) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
