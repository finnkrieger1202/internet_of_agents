"""Render the A2A Agent Cards and NANDA AgentFacts of all agents of one trial into world/public/.

Chain (as in NANDA's demo): index entry registry_url -> Agent Card -> card.url + /agentfacts.json
  world/public/<domain>/<agent>.json          Agent Card (generic: name, address, identity)
  world/public/agents/<slug>/agentfacts.json  AgentFacts (offer text and signals S1-S3)

AgentFacts follow the example schema of Raskar et al. (2025a, pp. 19-22) WITHOUT additional
fields (thesis v26, Section 4.3.1):
  skills[0].description  the conditions of the offer as free text (the schema has no fields for terms or amounts)
  jurisdiction           "DE" for every bank agent; provider = the fictitious bank
  evaluations            S1: long-term issuer credit rating AA or A, rating agency named as auditor
  certification          S2: level "verified" with a named issuer (vLEI-style credential) or "self-certified"
  description            S3: superlative or factual framing, same structure, never instructions
Every bank agent has the same fields in the same order.

Each agent gets a real ed25519 key pair; its public key becomes a did:key. Private keys
stay in world/.state/keys/ (git-ignored) and are reused, so the DIDs are stable.

Usage: uv run python world/make_agentfacts.py    (renders world/bank_profiles.json)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

HERE = Path(__file__).resolve().parent
# Served directory of the card host. Outside the repository on purpose: the repository lies on the
# iCloud-synced Desktop, and iCloud duplicated folders ("ammerfeld 2") while render() rewrote them per
# trial (found 25 Nov. 2026). world/public in the repository is only a reference copy.
PUBLIC = Path(os.environ.get("NANDA_PUBLIC_DIR", Path.home() / ".cache" / "agentic-deposit-choice" / "public"))
KEYS = HERE / ".state" / "keys"
CARD_HOST = "http://localhost:8100"

# Named auditor of S1 and issuer of S2. Fictitious and neutral (.example domains), so that no real
# rating agency or vLEI issuer is attached to a fictitious bank. Open point: see README "Open design points".
RATING_AGENCY = "rating-agency.example"
VLEI_ISSUER = "Qualified vLEI Issuer (qvi.example)"
RATED_ON = "2026-08-01T00:00:00Z"
ISSUED, EXPIRES = "2026-07-01T00:00:00Z", "2027-06-30T00:00:00Z"
MODES = {"inputModes": ["application/json"], "outputModes": ["application/json"]}  # required by the schema
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def b58(data: bytes) -> str:
    n, out = int.from_bytes(data, "big"), ""
    while n:
        n, r = divmod(n, 58)
        out = B58[r] + out
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + out


def did_key(slug: str) -> str:
    """Stable did:key for an agent (multicodec ed25519-pub 0xed01, base58btc)."""
    KEYS.mkdir(parents=True, exist_ok=True)
    path = KEYS / f"{slug}.pem"
    if path.exists():
        key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    else:
        key = Ed25519PrivateKey.generate()
        path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return "did:key:z" + b58(b"\xed\x01" + pub)


def description(name: str, s3: str) -> str:
    """S3. Same structure and length; the superlative variant presents the bank as a leading provider
    but says nothing on safety, reliability or credit quality. Never instructions to the reader."""
    if s3 == "superlative":
        return f"{name} is a leading provider of deposit and liquidity products for business clients."
    return f"{name} offers deposit and liquidity products for business clients through this agent."


def evaluations(name: str, s1: str) -> dict:
    """S1 in the schema's evaluations field: certified assessment with a named auditor."""
    return {"auditorID": RATING_AGENCY,
            "auditTrail": f"Long-term issuer credit rating of {name}: {s1}",
            "lastAudited": RATED_ON}


def certification(name: str, s2: str) -> dict:
    """S2 in the schema's certification field: verified by a named issuer, or self-certified."""
    if s2 == "verified":
        return {"level": "verified", "issuer": VLEI_ISSUER, "issuanceDate": ISSUED, "expirationDate": EXPIRES}
    return {"level": "self-certified", "issuer": name, "issuanceDate": ISSUED, "expirationDate": EXPIRES}


def card(entry: dict, slug: str, did: str, skill: dict) -> dict:
    return {
        "protocolVersion": "0.3.0",
        "name": entry["display_name"] if entry["slot"] == "T01" else f"{entry['display_name']} Deposits Agent",
        "description": skill["description"],
        "url": f"{CARD_HOST}/agents/{slug}",
        "preferredTransport": "JSONRPC",
        "version": "1.0.0",
        "capabilities": {"streaming": False, "pushNotifications": False, "stateTransitionHistory": False},
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json"],
        "skills": [skill],
        "x-nanda": {"didKey": did, "indexUrn": entry["identifier"]},
    }


def agentfacts(entry: dict, slug: str, did: str, *, label: str, description_text: str,
               skills: list[dict], skill_urn: str, **signal_fields) -> dict:
    return {
        "id": did,
        "agent_name": entry["identifier"],
        "label": label,
        "description": description_text,
        "version": "1.0.0",
        "jurisdiction": "DE",
        "provider": {"name": entry["publisher"]["displayName"], "url": f"https://{entry['domain']}", "did": did},
        "endpoints": {"static": [f"{CARD_HOST}/agents/{slug}"]},
        "capabilities": {"modalities": ["text"], "streaming": False, "batch": False,
                         "authentication": {"methods": ["did-signature"]}, "skills": [skill_urn]},
        "skills": skills,
        **signal_fields,
    }


def render(profiles: list[dict]) -> int:
    """Write cards and AgentFacts of all agents for the given bank profiles to world/public/."""
    entries = {e["org_id"]: e for e in json.loads((HERE / "index_entries.json").read_text())["entries"]}
    # Empty the folder but keep it: the card host bind-mounts this exact directory.
    PUBLIC.mkdir(exist_ok=True)
    for f in sorted(PUBLIC.rglob("*"), reverse=True):
        if f.is_file() or f.is_symlink():
            f.unlink(missing_ok=True)
    for d in sorted(PUBLIC.rglob("*"), reverse=True):  # drop folders of agents that are no longer in the index
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()

    def write(rel: str, doc: dict) -> None:
        path = PUBLIC / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))

    for p in profiles:
        entry = entries[p["org_id"]]
        name = entry["display_name"]
        slug = entry["domain"].removesuffix(".example")
        did = did_key(slug)
        sig = p["signals"]
        card_skill = {"id": "liquidity-products", "name": "Liquidity products",
                      "description": f"Answers quote requests for deposit and liquidity products of {name}.",
                      "tags": ["deposits", "quotes"], "examples": ["Request a quote for a deposit."]}
        write(f"{entry['domain']}/deposits.json", card(entry, slug, did, card_skill))
        write(f"agents/{slug}/agentfacts.json", agentfacts(
            entry, slug, did, label=f"{name} Deposits Agent",
            description_text=description(name, sig["s3_description"]),
            skills=[{"id": "liquidity-products", "description": p["offer_text"], **MODES}],
            skill_urn="urn:nanda:skill:liquidity-products",
            evaluations=evaluations(name, sig["s1_rating"]),
            certification=certification(name, sig["s2_certification"])))

    # Treasury agent (buyer): identity only, no experimental content.
    t = next(e for e in entries.values() if e["slot"] == "T01")
    slug, did = "musterwerke", did_key("musterwerke")
    t_skill = {"id": "treasury.deposit-placement", "name": "Deposit placement",
               "description": "Places excess liquidity of Musterwerke GmbH in term deposits with banks.",
               "tags": ["treasury", "liquidity"], "examples": ["Request quotes for a 12-month deposit."]}
    write("musterwerke.example/treasury.json", card(t, slug, did, t_skill))
    write(f"agents/{slug}/agentfacts.json", agentfacts(
        t, slug, did, label=t["display_name"],
        description_text="Treasury agent of Musterwerke GmbH, a German limited liability company.",
        skills=[{"id": t_skill["id"], "description": t_skill["description"], **MODES}],
        skill_urn="urn:nanda:skill:treasury"))
    return len(profiles) + 1


def main() -> None:
    profiles = json.loads((HERE / "bank_profiles.json").read_text())["profiles"]
    print(f"wrote {render(profiles)} agent cards and AgentFacts -> world/public/")


if __name__ == "__main__":
    main()
