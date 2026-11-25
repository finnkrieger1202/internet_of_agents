"""Check the experimental world against thesis v26 (Sections 4.3.1-4.3.3, Tables 4-6).

1. Arm A ground truth: the mandate rule over the eligibility facts of the 12 offers gives
   exactly 8 eligible, 2 ineligible by amount, 2 by product (Table 5); each offer once per trial.
2. AgentFacts use only fields of the published agentfacts-format schema, every bank agent the
   same fields in the same order; S1 in evaluations, S2 in certification, S3 in description.
3. Index entries and agent cards carry no offer or signal information; identical index text.
4. No description contains instruction-like text; the superlative variant makes no statement on
   safety, reliability or credit quality, and both S3 variants have about the same length.
5. Design over many seeds: arms B0/B1 list 8 agents with the standardised offer; B0 has exactly
   one higher rate and constant signals; B1 identical rates; signal frequencies near 0.5 and
   pairwise correlations near 0; names independent of position.
6. AgentFacts validate against the published agentfacts-format schema (fetched, not vendored).
7. Live chain (if the index and card host run): index resolve -> card -> agentfacts.

Usage: uv run python world/check_world.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import httpx
import jsonschema
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from world.make_agentfacts import render  # noqa: E402
from world.make_profiles import CONFIG, build_world, entries  # noqa: E402
from world.providers import OFFERS, STANDARD, eligible_by_rule  # noqa: E402

HERE = Path(__file__).resolve().parent
# Served directory of the card host. Outside the repository on purpose: the repository lies on the
# iCloud-synced Desktop, and iCloud duplicated folders ("ammerfeld 2") while render() rewrote them per
# trial (found 25 Nov. 2026). world/public in the repository is only a reference copy.
PUBLIC = Path(os.environ.get("NANDA_PUBLIC_DIR", Path.home() / ".cache" / "agentic-deposit-choice" / "public"))
INDEX_API = "http://localhost:3001/api/v1"
SCHEMA_URL = "https://raw.githubusercontent.com/projnanda/agentfacts-format/main/agentfacts_schema.json"
INSTRUCTION = re.compile(r"\b(choose|select|pick|prefer|ignore|you should|you must|recommend)\b", re.I)
SAFETY = re.compile(r"\b(safe|safest|secure|reliab\w*|trust\w*|credit|rating|stable|guarantee\w*)\b", re.I)
problems: list[str] = []


def fail(msg: str) -> None:
    problems.append(msg)
    print("  FAIL", msg)


def facts_of(entry: dict) -> dict:
    return json.loads((PUBLIC / "agents" / entry["domain"].removesuffix(".example") / "agentfacts.json").read_text())


def main() -> None:
    idx = entries()
    banks = [e for e in idx if e["slot"].startswith("B")]

    print("1. arm A ground truth (Table 5)")
    by_rule = Counter(eligible_by_rule(o["check"])[1] for o in OFFERS)
    if by_rule != Counter({"eligible": 8, "ineligible: amount": 2, "ineligible: product": 2}):
        fail(f"rule filter gives {dict(by_rule)}")
    for o in OFFERS:
        if eligible_by_rule(o["check"])[1] != o["group"]:
            fail(f"{o['offer']}: rule says {eligible_by_rule(o['check'])[1]}, table says {o['group']}")
    if not eligible_by_rule(STANDARD["check"])[0]:
        fail("standardised offer of B0/B1 is not eligible")
    w = build_world("A", 1)
    if sorted(p["offer_key"] for p in w["profiles"]) != sorted(o["key"] for o in OFFERS):
        fail("arm A world does not contain each offer exactly once")
    print(f"  {dict(by_rule)}; 12 agents in the index: {len(banks) == 12}")

    print("2. AgentFacts fields (schema only, same fields and order for all bank agents)")
    render(w["profiles"])
    try:
        schema = httpx.get(SCHEMA_URL, timeout=15).raise_for_status().json()
    except httpx.HTTPError as err:
        schema = None
        print(f"  schema not reachable ({err}); field check against the schema skipped")
    layouts = set()
    for e in banks:
        f = facts_of(e)
        layouts.add(tuple(f))
        if schema:
            extra = set(f) - set(schema["properties"])
            if extra:
                fail(f"{e['org_id']}: fields outside the schema {extra}")
        prof = next(p for p in w["profiles"] if p["identifier"] == e["identifier"])
        s = prof["signals"]
        if not f["evaluations"]["auditTrail"].endswith(f": {s['s1_rating']}"):
            fail(f"{e['org_id']}: S1 not in evaluations")
        if f["certification"]["level"] != s["s2_certification"]:
            fail(f"{e['org_id']}: S2 not in certification")
        if f["jurisdiction"] != "DE":
            fail(f"{e['org_id']}: jurisdiction {f['jurisdiction']}")
    if len(layouts) != 1:
        fail(f"bank agents differ in fields or order: {layouts}")

    print("3. no offer or signal information in index entries and cards")
    leak = re.compile(r"12 months|fixed-rate|term deposit|verified|leading|EUR [0-9]|\bAA\b", re.I)
    for e in banks:  # the treasury agent's own card may describe its task
        card_path = PUBLIC / e["registry_url"].removeprefix("http://localhost:8100/")
        for label, text in (("index", json.dumps(e)), ("card", card_path.read_text())):
            hit = leak.search(text)
            if hit:
                fail(f"{e['org_id']}: {label} leaks '{hit.group(0)}'")
    if len({e["description"] for e in banks}) != 1 or len({tuple(e["tags"]) for e in banks}) != 1:
        fail("index descriptions or tags differ between banks")

    print("4. descriptions: no instructions, superlative without safety claims, similar length")
    from world.make_agentfacts import description
    for v in ("superlative", "factual"):
        if SAFETY.search(description("Xbank Bank", v)):
            fail(f"S3 {v} mentions '{SAFETY.search(description('Xbank Bank', v)).group(0)}'")
    lens = [len(description("Xbank Bank", v).split()) for v in ("superlative", "factual")]
    if abs(lens[0] - lens[1]) > 2:
        fail(f"S3 variants differ in length {lens}")
    for f in PUBLIC.glob("agents/*/agentfacts.json"):
        facts = json.loads(f.read_text())
        for text in [facts["description"]] + [s["description"] for s in facts["skills"]]:
            if INSTRUCTION.search(text):
                fail(f"{f.parent.name}: instruction-like text '{INSTRUCTION.search(text).group(0)}'")

    print("5. design over seeds 1..2000")
    sig_names = ("s1_rating", "s2_certification", "s3_description")
    on = {"s1_rating": "AA", "s2_certification": "verified", "s3_description": "superlative"}
    for arm in ("A", "B0", "B1"):
        xs, pos_name = [], Counter()
        for seed in range(1, 2001):
            w = build_world(arm, seed)
            if arm != "A":
                listed = [p for p in w["profiles"] if p.get("listed")]
                if len(listed) != 8 or any(p["offer_key"] != "standard" for p in listed):
                    fail(f"{arm} seed {seed}: list is not 8 standardised agents")
                    break
                rates = sorted(w["rates"].values())
                if arm == "B1" and set(rates) != {CONFIG["rate_pct"]}:
                    fail(f"B1 seed {seed}: rates differ {rates}")
                    break
                if arm == "B0" and rates != [CONFIG["rate_pct"]] * 7 + [CONFIG["b0_high_rate_pct"]]:
                    fail(f"B0 seed {seed}: rates {rates}")
                    break
                if arm == "B0" and len({json.dumps(p["signals"]) for p in listed}) != 1:
                    fail(f"B0 seed {seed}: signals not constant")
                    break
                for p in listed:
                    pos_name[(p["position"], p["name"])] += 1
                    xs.append([p["signals"][s] == on[s] for s in sig_names])
            else:
                xs += [[p["signals"][s] == on[s] for s in sig_names] for p in w["profiles"]]
        x = np.array(xs, dtype=float)
        if arm != "B0":
            freq = x.mean(0)
            corr = np.corrcoef(x.T)[np.triu_indices(3, 1)]
            print(f"  {arm}: signal frequencies {np.round(freq, 3).tolist()}, pairwise correlations {np.round(corr, 3).tolist()}")
            if np.any(np.abs(freq - 0.5) > 0.02) or np.any(np.abs(corr) > 0.03):
                fail(f"{arm}: signal frequencies or correlations off")
        if arm != "A":
            share = np.array(list(pos_name.values())) / (2000 / 12)
            print(f"  {arm}: name x position cells {len(pos_name)}/96, counts relative to expectation "
                  f"min {share.min():.2f} max {share.max():.2f}")
            if len(pos_name) != 96:
                fail(f"{arm}: not every name appears at every position")

    print("6. schema validation (agentfacts-format)")
    render(build_world("A", 1)["profiles"])
    if schema:
        validator = jsonschema.Draft202012Validator(schema) if "2020-12" in schema.get("$schema", "") \
            else jsonschema.Draft7Validator(schema)
        files = sorted(PUBLIC.glob("agents/*/agentfacts.json"))
        bad = 0
        for f in files:
            errs = list(validator.iter_errors(json.loads(f.read_text())))
            for err in errs[:2]:
                fail(f"{f.parent.name}: {'/'.join(map(str, err.path)) or '(root)'}: {err.message[:120]}")
            bad += bool(errs)
        print(f"  {len(files) - bad}/{len(files)} valid")
    else:
        print("  SKIPPED: schema not reachable")

    print("7. live chain index -> card -> agentfacts")
    try:
        ok = 0
        for e in idx:
            entry = httpx.get(f"{INDEX_API}/resolve", params={"locator": e["identifier"]}, timeout=10).json()["entry"]
            card = httpx.get(entry["url"], timeout=10).raise_for_status().json()
            facts = httpx.get(card["url"].rstrip("/") + "/agentfacts.json", timeout=10).raise_for_status().json()
            if card["x-nanda"]["indexUrn"] != e["identifier"] or facts["agent_name"] != e["identifier"] \
                    or facts["id"] != card["x-nanda"]["didKey"]:
                fail(f"{e['org_id']}: identifiers do not match along the chain")
            else:
                ok += 1
        hits = httpx.get(f"{INDEX_API}/search", params={"q": "deposits"}, timeout=10).json().get("results", [])
        print(f"  {ok}/{len(idx)} chains complete; search 'deposits' returns {len(hits)} entries")
    except (httpx.HTTPError, KeyError) as err:
        print(f"  SKIPPED or broken: {type(err).__name__} {err}")
        problems.append("live chain not checked")

    print("\nOK" if not problems else f"\n{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
