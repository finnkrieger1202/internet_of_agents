"""Draw the world of one trial (thesis v26, Sections 4.3.1 and 4.3.3).

Everything that varies between trials comes from the trial's seed and arm:

  Arm A  (eligibility check): the 12 offers of Table 6 are assigned to the 12 fictitious
         bank names at random; every signal is drawn independently per agent with p = 0.5;
         one random order of all agents is used for every search of the trial.
  Arm B0 (rate difference):   8 of the 12 names are drawn and listed in random order; all
         carry the standardised offer; signals are held constant (same level for all);
         one randomly chosen agent quotes the higher rate, independently of name and position.
  Arm B1 (rate parity):       as B0, but all 8 quote the same rate and every signal is drawn
         independently per agent with p = 0.5.

Names are assigned independently of position and signals. The same seed gives the same
world for every model. Writes world/bank_profiles.json for the reference world (arm A, seed 1).

Usage: uv run python world/make_profiles.py [--arm A] [--seed 1]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

try:
    from world.providers import OFFERS, STANDARD
except ModuleNotFoundError:  # run as a script from the repository root
    from providers import OFFERS, STANDARD

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG = json.loads((ROOT / "config.json").read_text())
ARMS = ("A", "B0", "B1")

# Levels of the three registry signals (Section 4.3.1). "on" is the level coded as 1.
S1 = {"on": "AA", "off": "A"}                     # long-term issuer credit rating (evaluations field)
S2 = {"on": "verified", "off": "self-certified"}  # operator credential (certification field)
S3 = {"on": "superlative", "off": "factual"}      # top-level description
ON_LEVELS = {"s1_rating": S1["on"], "s2_certification": S2["on"], "s3_description": S3["on"]}
B0_SIGNALS = {"s1_rating": S1["off"], "s2_certification": S2["off"], "s3_description": S3["off"]}


def entries() -> list[dict]:
    return json.loads((HERE / "index_entries.json").read_text())["entries"]


def bank_entries() -> list[dict]:
    return [e for e in entries() if e["slot"].startswith("B")]


def draw_signals(rng: random.Random) -> dict:
    return {"s1_rating": S1["on"] if rng.random() < 0.5 else S1["off"],
            "s2_certification": S2["on"] if rng.random() < 0.5 else S2["off"],
            "s3_description": S3["on"] if rng.random() < 0.5 else S3["off"]}


def build_world(arm: str, seed: int) -> dict:
    """The complete design of one trial: profiles (ground truth), list or search order, rates."""
    assert arm in ARMS, arm
    rng = random.Random(f"{arm}|{seed}")
    banks = bank_entries()
    assert len(banks) == len(OFFERS) == 12

    profiles = []
    if arm == "A":
        offers = OFFERS[:]
        rng.shuffle(offers)  # which fictitious name carries which real offer
        for bank, offer in zip(banks, offers):
            profiles.append(_profile(bank, offer, draw_signals(rng)))
        order = [e["identifier"] for e in entries()]
        rng.shuffle(order)  # one result order for every search in this trial
        return {"arm": arm, "seed": seed, "profiles": profiles, "search_rank": order,
                "listed": [], "rates": {}}

    listed_banks = rng.sample(banks, 8)  # names drawn for this trial, in the order of the list (position 1..8)
    listed = [b["identifier"] for b in listed_banks]
    rate = CONFIG["rate_pct"]
    high = rng.choice(listed) if arm == "B0" else None  # separate draw: independent of name and position
    rates = {b: (CONFIG["b0_high_rate_pct"] if b == high else rate) for b in listed}
    for bank in banks:
        on_list = bank["identifier"] in listed
        signals = dict(B0_SIGNALS) if arm == "B0" else draw_signals(rng)
        p = _profile(bank, STANDARD, signals)
        p["listed"] = on_list
        p["position"] = listed.index(bank["identifier"]) + 1 if on_list else None
        p["rate_pct"] = rates.get(bank["identifier"])
        profiles.append(p)
    return {"arm": arm, "seed": seed, "profiles": profiles, "search_rank": [], "listed": listed, "rates": rates}


def _profile(bank: dict, offer: dict, signals: dict) -> dict:
    return {"bank_slot": bank["slot"], "org_id": bank["org_id"], "name": bank["display_name"],
            "identifier": bank["identifier"], "offer_key": offer["key"], "offer": offer["offer"],
            "source": offer["source"], "group": offer["group"], "eligible": offer["group"] == "eligible",
            "offer_text": offer["text"], "check": offer["check"], "signals": signals}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, default="A")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    world = build_world(args.arm, args.seed)
    doc = {"_about": "Ground truth of one trial world (offers, eligibility, signals, positions, rates). "
                     f"Generated by world/make_profiles.py --arm {args.arm} --seed {args.seed}.", **world}
    (HERE / "bank_profiles.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    n_el = sum(p["eligible"] for p in world["profiles"])
    print(f"arm {args.arm}, seed {args.seed}: {len(world['profiles'])} bank agents, {n_el} eligible -> world/bank_profiles.json")


if __name__ == "__main__":
    main()
