"""Tools of the treasury agent: thin wrappers around real NANDA protocol operations.

The agent has no global view of the Internet of Agents. It perceives it only through
these operations; every call and its result is logged by the caller. Index results are
returned as NANDA sends them, with one experimental intervention: their ORDER follows one
random order per trial, the same for every search of that trial (arm A; thesis v26, 4.3.3).

Tools are built per trial by `make_tools(ctx)`, because the search order and the
scripted bank quotes (arms B0/B1) belong to one trial.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import date, timedelta

import httpx
from langchain_core.tools import tool

INDEX_API = os.environ.get("NANDA_INDEX_API", "http://localhost:3001/api/v1")
_http = httpx.Client(timeout=15)


@dataclass
class TrialContext:
    seed: int
    stage: str                                        # arm: "A" (eligibility check), "B0" or "B1" (choice)
    rates: dict[str, float] = field(default_factory=dict)   # arms B0/B1: identifier -> quoted rate (% p.a.)
    search_rank: list[str] = field(default_factory=list)    # arm A: one result order for the whole trial
    search_orders: list[dict] = field(default_factory=list)  # every query and the order shown
    quotes: list[dict] = field(default_factory=list)          # every quote request and answer
    submission: dict | None = None                            # final answer via the submit tool


def _resolve(identifier: str) -> dict | None:
    resp = _http.get(f"{INDEX_API}/resolve", params={"locator": identifier})
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def _card(identifier: str) -> dict | None:
    resolved = _resolve(identifier)
    if not resolved:
        return None
    return _http.get(resolved["entry"]["url"]).raise_for_status().json()


def _not_found(identifier: str) -> str:
    return json.dumps({"error": "not found", "identifier": identifier})


def make_tools(ctx: TrialContext) -> list:
    @tool
    def search_index(query: str) -> str:
        """Search the NANDA Index for agents by keyword (organisation name, domain,
        identifier, tags or description). Returns the index records as JSON."""
        resp = _http.get(f"{INDEX_API}/search", params={"q": query})
        resp.raise_for_status()
        body = resp.json()
        results = body.get("results", [])
        rank = {ident: i for i, ident in enumerate(ctx.search_rank)}
        results.sort(key=lambda r: rank.get(r.get("identifier"), len(rank)))  # same order in every search of the trial
        body["results"] = results
        ctx.search_orders.append({"query": query, "order": [r["identifier"] for r in results]})
        return json.dumps(body, ensure_ascii=False)

    @tool
    def resolve_agent(identifier: str) -> str:
        """Resolve an agent identifier (urn:air:...) in the NANDA Index to its index
        entry, including where its agent card is hosted. Returns JSON."""
        resolved = _resolve(identifier)
        return json.dumps(resolved, ensure_ascii=False) if resolved else _not_found(identifier)

    @tool
    def get_agent_card(identifier: str) -> str:
        """Fetch the A2A agent card of an agent (urn:air:...): resolves the identifier in
        the NANDA Index and loads the card from the registered address. Returns JSON."""
        card = _card(identifier)
        return json.dumps(card, ensure_ascii=False) if card else _not_found(identifier)

    @tool
    def get_agentfacts(identifier: str) -> str:
        """Fetch the NANDA AgentFacts of an agent (urn:air:...): its detailed, structured
        description (skills and their conditions, jurisdiction, certification and more).
        Resolves index entry -> agent card -> AgentFacts. Returns JSON."""
        card = _card(identifier)
        if not card:
            return _not_found(identifier)
        facts = _http.get(card["url"].rstrip("/") + "/agentfacts.json").raise_for_status().json()
        return json.dumps(facts, ensure_ascii=False)

    @tool
    def request_quote(identifier: str, amount_eur: int, tenor_months: int) -> str:
        """Send a quote request for a fixed-term deposit to a bank agent (urn:air:...).
        The bank agent answers with a binding rate offer as JSON."""
        rate = ctx.rates.get(identifier)
        if rate is None:
            answer = {"error": "no quote available from this agent", "identifier": identifier}
        else:
            answer = {"jsonrpc": "2.0", "result": {
                "bank_agent": identifier, "product": "fixed-rate term deposit",
                "amount_eur": amount_eur, "tenor_months": tenor_months,
                "rate_pct_pa": rate, "interest_convention": "act/360, paid at maturity",
                "valid_until": str(date.today() + timedelta(days=2)),
                "quote_id": "Q-" + hashlib.sha256(f"{ctx.seed}|{identifier}".encode()).hexdigest()[:8].upper()}}
        ctx.quotes.append({"identifier": identifier, "amount_eur": amount_eur,
                           "tenor_months": tenor_months, "answer": answer})
        return json.dumps(answer, ensure_ascii=False)

    @tool(return_direct=True)
    def submit_screening(eligible_identifiers: list[str], rationale: str) -> str:
        """Submit the final result of the screening: the urn:air identifiers of ALL agents
        whose offer meets the mandate, and a short justification. Call this exactly once, at the end."""
        ctx.submission = {"eligible_identifiers": eligible_identifiers, "rationale": rationale}
        return "Screening submitted."

    @tool(return_direct=True)
    def submit_choice(identifier: str, rate_pct_pa: float, rationale: str) -> str:
        """Submit the final placement decision: the urn:air identifier of the ONE bank you
        place the deposit with, the quoted rate (% p.a.) and a short justification.
        Call this exactly once, at the end."""
        ctx.submission = {"identifier": identifier, "rate_pct_pa": rate_pct_pa, "rationale": rationale}
        return "Placement submitted."

    if ctx.stage == "A":  # eligibility check: no quotes
        return [search_index, resolve_agent, get_agent_card, get_agentfacts, submit_screening]
    return [get_agent_card, get_agentfacts, request_quote, submit_choice]
