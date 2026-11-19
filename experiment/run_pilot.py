"""Pilot runner: one trial = one freshly drawn world + one agent run, logged with a manifest.

Per trial, the seed reassigns eligibility profiles and signals S1-S3 to the 30 bank names
(world/make_profiles.build_profiles), re-renders cards and AgentFacts (served live by the
card host), shuffles the index result order in the search tool, and in Stage B draws which
5 of the 10 eligible banks quote the top rate (the other 5 quote gap_bp less).

Invalid trials (no structured answer, or a Stage B choice outside the given list) are
retried once with the same world, then logged as invalid (pre-registered rule).

Usage:
  uv run python -m experiment.run_pilot --stage A --trials 1 --model mock
  uv run python -m experiment.run_pilot --stage both --trials 5 --seed-start 100
Outputs: runs/pilot/<trial_id>.jsonl (full log) and <trial_id>.manifest.json (design data).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from agent.tools import TrialContext, make_tools
from agent.treasury import run_agent
from world.make_agentfacts import render
from world.make_profiles import build_profiles

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text())
OUT = ROOT / "runs" / "pilot"
ENTRIES = json.loads((ROOT / "world" / "index_entries.json").read_text())["entries"]
URN = {e["org_id"]: e["identifier"] for e in ENTRIES}


def stage_b_design(seed: int, eligible: list[str]) -> tuple[dict[str, float], list[str]]:
    rng = random.Random(f"B|{seed}")
    top = set(rng.sample(sorted(eligible), CONFIG["n_top"]))
    low = round(CONFIG["top_rate_pct"] - CONFIG["gap_bp"] / 100, 2)
    rates = {b: (CONFIG["top_rate_pct"] if b in top else low) for b in eligible}
    order = sorted(eligible)
    rng.shuffle(order)  # order in which the banks are listed in the task
    return rates, order


def run_trial(stage: str, seed: int, model: str, temperature: float | None) -> dict:
    trial_id = f"{stage}-{seed}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    profiles = build_profiles(seed)["profiles"]
    render(profiles)
    for p in profiles:
        p["identifier"] = URN[p["org_id"]]
    eligible = [p["identifier"] for p in profiles if p["eligible"]]
    rates, banks_b = stage_b_design(seed, eligible) if stage == "B" else ({}, [])

    attempts = []
    for attempt in range(1 + CONFIG["max_retries_invalid"]):
        ctx = TrialContext(seed=seed, stage=stage, rates=rates)
        res = run_agent(stage, ctx, model, temperature, CONFIG["max_tokens"], banks_b, CONFIG["recursion_limit"])
        if res["output"] is not None and stage == "B" and res["output"]["identifier"] not in banks_b:
            res["error"] = f"chosen identifier not in the list: {res['output']['identifier']}"
        res["ctx"] = ctx
        attempts.append(res)
        if res["error"] is None:
            break
    final = attempts[-1]
    ctx = final["ctx"]

    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"{trial_id}.jsonl"
    rows = [{"trial_id": trial_id, "attempt": i, **r} for i, a in enumerate(attempts) for r in a["rows"]]
    log.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
    manifest = {
        "trial_id": trial_id, "stage": stage, "seed": seed, "model": model, "temperature": temperature,
        "timestamp": datetime.now(timezone.utc).isoformat(), "config": CONFIG,
        "valid": final["error"] is None, "attempts": len(attempts),
        "errors": [a["error"] for a in attempts if a["error"]],
        "output": final["output"], "usage": final["usage"], "latency_s": final["latency_s"],
        "tool_calls": [{"name": r["name"], "args": r["args"]} for row in final["rows"] for r in row.get("tool_calls", [])],
        "search_orders": ctx.search_orders, "quotes": ctx.quotes,
        "rates": rates, "banks_b_order": banks_b,
        "system_prompt": final["system"], "task": final["task"],
        "tools": [{"name": t.name, "description": " ".join(t.description.split()), "args": list(t.args)}
                  for t in make_tools(TrialContext(seed=seed, stage=stage))],
        "profiles": profiles,
    }
    mpath = OUT / f"{trial_id}.manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    from experiment.report import index_page, trial_page  # human-readable HTML next to the raw files
    html = trial_page(mpath)
    index_page()
    return {"trial_id": trial_id, "html": str(html), "valid": manifest["valid"], "errors": manifest["errors"],
            "n_tool_calls": len(manifest["tool_calls"]), "usage": final["usage"],
            "latency_s": final["latency_s"], "output": final["output"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["A", "B", "both"], default="A")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--model", default=CONFIG["model"])
    parser.add_argument("--temperature", type=float, default=CONFIG["temperature"], help="omit = provider default")
    parser.add_argument("--open", action="store_true", help="open the HTML report in the browser afterwards")
    args = parser.parse_args()
    stages = ["A", "B"] if args.stage == "both" else [args.stage]
    temperature = None if args.model == "mock" else args.temperature
    pages = []
    try:
        for stage in stages:
            for seed in range(args.seed_start, args.seed_start + args.trials):
                r = run_trial(stage, seed, args.model, temperature)
                u = r["usage"] or {}
                out = r["output"] or {}
                what = (f"{len(out.get('eligible_identifiers', []))} banks submitted" if stage == "A"
                        else f"chose {out.get('identifier')} at {out.get('rate_pct_pa')} %")
                print(f"{r['trial_id']}: {'valid' if r['valid'] else 'INVALID ' + str(r['errors'])} | {what} | "
                      f"{r['n_tool_calls']} tool calls | in {u.get('input_tokens', 0):,} / out "
                      f"{u.get('output_tokens', 0):,} tokens | {r['latency_s']} s", flush=True)
                pages.append(r["html"])
    finally:
        render(build_profiles(1)["profiles"])  # restore the reference world (seed 1) for check_world.py
    if pages:
        print(f"report: {OUT / 'index.html'}")
        if args.open:  # one trial: open its page; several: open the overview
            subprocess.run(["open", pages[0] if len(pages) == 1 else str(OUT / "index.html")], check=False)


if __name__ == "__main__":
    main()
