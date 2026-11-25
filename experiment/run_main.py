"""Main run (thesis v32, Section 4.3.3 and Table 5): arms A and B0 with 50 trials per model, arm B1 with 250.

Seeds start at 1 (the pilot used 9000-9006). Trials are interleaved: for every seed, all three models run
one after the other, so that an interruption leaves the models balanced. A trial whose manifest already
exists in runs/main is skipped, so the run can be restarted with the same command.

Usage:  uv run python -m experiment.run_main            (writes to runs/main)
"""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("RUN_NAME", "main")

from experiment.run_pilot import CONFIG, OUT, run_trial  # noqa: E402  (OUT depends on RUN_NAME)
from world.make_agentfacts import render  # noqa: E402
from world.make_profiles import build_world  # noqa: E402

PLAN = [("A", CONFIG["trials_per_model"]["A"]), ("B0", CONFIG["trials_per_model"]["B0"]),
        ("B1", CONFIG["trials_per_model"]["B1"])]


def done() -> set[tuple[str, int, str]]:
    out = set()
    for p in OUT.glob("*.manifest.json"):
        m = json.loads(p.read_text())
        out.add((m["stage"], m["seed"], m["model"]))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    finished = done()
    total = sum(n for _, n in PLAN) * len(CONFIG["models"])
    count, started = len(finished), time.time()
    log = (OUT / "progress.log").open("a")
    try:
        for stage, n in PLAN:
            for seed in range(1, n + 1):
                for model in CONFIG["models"]:
                    if (stage, seed, model) in finished:
                        continue
                    r = run_trial(stage, seed, model, CONFIG["temperature"])
                    count += 1
                    u = r["usage"] or {}
                    line = (f"{count}/{total} {r['trial_id']} {model} {'valid' if r['valid'] else 'INVALID ' + str(r['errors'])[:200]}"
                            f" | in {u.get('input_tokens', 0)} out {u.get('output_tokens', 0)} | {r['latency_s']} s"
                            f" | elapsed {int(time.time() - started)} s")
                    print(line, flush=True)
                    log.write(line + "\n")
                    log.flush()
    finally:
        log.close()
        render(build_world("A", 1)["profiles"])  # reference world for check_world.py
        from experiment.report import index_page
        index_page()


if __name__ == "__main__":
    main()
