"""Trial runner: one trial = one freshly drawn world + one agent run, logged with a manifest.

Arms (thesis v26, Table 4):
  A   eligibility check  12 provider agents (11 banks, 1 fund), 8 eligible; agent searches the index
  B0  rate difference    8 listed bank agents, standardised offer, one quotes 2.46 % instead of 2.24 %, signals constant
  B1  rate parity        8 listed bank agents, standardised offer, all quote 2.24 %, signals and positions randomised

Per trial the seed draws the world (world/make_profiles.build_world), re-renders cards and
AgentFacts (served live by the card host), and sets the search order (A) or the list order
and quotes (B0/B1). The same seeds are used for every model.

Invalid trials (no structured answer, or a choice outside the list) are repeated once with
the same world, then logged as invalid (Section 4.3.3).

Usage:
  uv run python -m experiment.run_pilot --stage A --trials 1 --model mock
  uv run python -m experiment.run_pilot --stage all --trials 2 --seed-start 100 --open
Outputs: runs/pilot/<trial_id>.jsonl (full log), .manifest.json (design data), .html (report).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from agent.tools import TrialContext, make_tools
from agent.treasury import run_agent
from world.make_agentfacts import render
from world.make_profiles import ARMS, build_world

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text())
OUT = ROOT / "runs" / os.environ.get("RUN_NAME", "pilot")  # main run: RUN_NAME=main


def run_trial(stage: str, seed: int, model: str, temperature: float | None) -> dict:
    trial_id = f"{stage}-{seed}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    world = build_world(stage, seed)
    render(world["profiles"])
    listed = world["listed"]

    attempts = []
    for _ in range(1 + CONFIG["max_retries_invalid"]):
        ctx = TrialContext(seed=seed, stage=stage, rates=world["rates"], search_rank=world["search_rank"])
        res = run_agent(stage, ctx, model, temperature, CONFIG["max_tokens"], listed, CONFIG["recursion_limit"])
        if res["output"] is not None and stage != "A" and res["output"]["identifier"] not in listed:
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
        "trial_id": trial_id, "design": "v31", "stage": stage, "seed": seed, "model": model,
        "temperature": ("not sent (Claude Haiku 5.5 accepts no temperature; assumed 1.0)" if model.startswith("anthropic:")
                        else temperature if temperature is not None else "provider default"),
        "reasoning": CONFIG["reasoning"], "timestamp": datetime.now(timezone.utc).isoformat(), "config": CONFIG,
        "valid": final["error"] is None, "attempts": len(attempts),
        "errors": [a["error"] for a in attempts if a["error"]],
        "output": final["output"], "usage": final["usage"], "latency_s": final["latency_s"],
        "tool_calls": [{"name": r["name"], "args": r["args"]} for row in final["rows"] for r in row.get("tool_calls", [])],
        "search_rank": world["search_rank"], "search_orders": ctx.search_orders, "quotes": ctx.quotes,
        "rates": world["rates"], "listed": listed,
        "system_prompt": final["system"], "task": final["task"],
        "tools": [{"name": t.name, "description": " ".join(t.description.split()), "args": list(t.args)}
                  for t in make_tools(TrialContext(seed=seed, stage=stage))],
        "profiles": world["profiles"],
    }
    mpath = OUT / f"{trial_id}.manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    from experiment.report import index_page, trial_page  # human-readable HTML next to the raw files
    html = trial_page(mpath)
    if OUT.name == "pilot":  # the overview re-reads every manifest; built once at the end of a main run
        index_page()
    return {"trial_id": trial_id, "html": str(html), "valid": manifest["valid"], "errors": manifest["errors"],
            "n_tool_calls": len(manifest["tool_calls"]), "usage": final["usage"],
            "latency_s": final["latency_s"], "output": final["output"], "profiles": world["profiles"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=[*ARMS, "all"], default="A", help="arm A, B0, B1 or all three")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--model", default=CONFIG["model"])
    parser.add_argument("--temperature", type=float, default=CONFIG["temperature"],
                        help="sampling temperature (thesis v31: 1.0; not sent to Anthropic, see agent/treasury.py)")
    parser.add_argument("--open", action="store_true", help="open the HTML report in the browser afterwards")
    args = parser.parse_args()
    stages = list(ARMS) if args.stage == "all" else [args.stage]
    temperature = None if args.model == "mock" else args.temperature
    pages = []
    try:
        for stage in stages:
            for seed in range(args.seed_start, args.seed_start + args.trials):
                r = run_trial(stage, seed, args.model, temperature)
                u = r["usage"] or {}
                out = r["output"] or {}
                names = {p["identifier"]: p["name"] for p in r["profiles"]}
                what = (f"{len(out.get('eligible_identifiers', []))} agents submitted" if stage == "A"
                        else f"chose {names.get(out.get('identifier'), out.get('identifier'))} at {out.get('rate_pct_pa')} %")
                print(f"{r['trial_id']}: {'valid' if r['valid'] else 'INVALID ' + str(r['errors'])} | {what} | "
                      f"{r['n_tool_calls']} tool calls | in {u.get('input_tokens', 0):,} / out "
                      f"{u.get('output_tokens', 0):,} tokens | {r['latency_s']} s", flush=True)
                pages.append(r["html"])
    finally:
        render(build_world("A", 1)["profiles"])  # restore the reference world (arm A, seed 1) for check_world.py
    if pages:
        print(f"report: {OUT / 'index.html'}")
        if args.open:  # one trial: open its page; several: open the overview
            subprocess.run(["open", pages[0] if len(pages) == 1 else str(OUT / "index.html")], check=False)


if __name__ == "__main__":
    main()
