"""The 12 offers mirrored in the registry of arm A, and the standardised offer of arms B0/B1.

Source: thesis v26, Section 4.3.1, Table 5 (composition) and Table 6 (conditions, taken from
the providers' own documentation, retrieved 16 Nov. 2026, archived as PDF in the thesis
folder `Internetquellen/`). The `offer` label and `source` are ground truth only: the agent
never sees a real provider name. What the agent sees is `text`, the free-text skill
description in the AgentFacts (the schema has no fields for terms or amounts).

`check` holds the eligibility facts against the mandate (EUR 3m, 12 months, fixed-rate bank
deposit, GmbH as a new client that accepts opening an account). world/check_world.py derives
eligibility from these facts and compares it with `group`.
"""

from __future__ import annotations

MANDATE_EUR = 3_000_000

# group: "eligible" | "ineligible: amount" | "ineligible: product"  (Table 5)
OFFERS = [
    {"key": "volkswagen", "offer": "Volkswagen Bank – Festgeld Business", "source": "Volkswagen Bank (n.d.; 2026)",
     "group": "eligible",
     "text": "Fixed-rate term deposit for companies entered in a public register. Terms from 90 to 720 days. "
             "Amounts from EUR 5,000 to EUR 250 million. Requires a business current account with the bank.",
     "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": 250_000_000, "open_to_gmbh": True}},
    {"key": "dkb", "offer": "DKB – Festgeld", "source": "DKB (2026)",
     "group": "eligible",
     "text": "Fixed-rate term deposit for business clients. Terms from 3 months to 10 years. No maximum amount.",
     "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": None, "open_to_gmbh": True}},
    {"key": "fyrst", "offer": "FYRST – Festgeldkonto", "source": "FYRST (2026)",
     "group": "eligible",
     "text": "Fixed-rate term deposit for sole traders and legal entities with a business account with the bank. "
             "Terms from 1 to 12 months. Amounts from EUR 50,000 to EUR 5 million, new money only.",
     "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": 5_000_000, "open_to_gmbh": True}},
    {"key": "deutsche-bank", "offer": "Deutsche Bank – Business Festgeld", "source": "Deutsche Bank (2026)",
     "group": "eligible",
     "text": "Fixed-rate term deposit for business assets. Terms of 3, 6 or 12 months. "
             "Amounts from EUR 50,000 to EUR 5 million, new money only.",
     "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": 5_000_000, "open_to_gmbh": True}},
    {"key": "postbank", "offer": "Postbank – Business Termingeld", "source": "Postbank (n.d.)",
     "group": "eligible",
     "text": "Fixed-rate term deposit for business assets. Terms of 3, 6 or 12 months. "
             "Amounts from EUR 50,000 to EUR 5 million, new money only. Requires a business account with the bank.",
     "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": 5_000_000, "open_to_gmbh": True}},
    {"key": "commerzbank", "offer": "Commerzbank – Festgeld for business clients", "source": "Commerzbank (n.d.)",
     "group": "eligible",
     "text": "Fixed-rate term deposit for business clients. Several terms, including 12 months. "
             "Amounts from EUR 1,000 to EUR 5 million.",
     "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": 5_000_000, "open_to_gmbh": True}},
    {"key": "gefa", "offer": "GEFA Bank – FestGeld Business", "source": "GEFA Bank (n.d.)",
     "group": "eligible",
     "text": "Fixed-rate term deposit for GmbH, GmbH & Co. KG, KG, OHG and UG. Terms from 3 to 60 months. "
             "Amounts from EUR 10,000 to EUR 10 million; amounts above EUR 1 million on request.",
     "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": 10_000_000, "open_to_gmbh": True}},
    {"key": "procredit", "offer": "ProCredit Bank – term deposit for business clients", "source": "ProCredit Bank (n.d.)",
     "group": "eligible",
     "text": "Fixed-rate term deposit for businesses, associations, foundations and municipalities. "
             "Terms from 3 months to 10 years. Amounts from EUR 5,000; no maximum stated.",
     "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": None, "open_to_gmbh": True}},
    {"key": "ing", "offer": "ING – Business Festgeld", "source": "ING (n.d.)",
     "group": "ineligible: amount",
     "text": "Fixed-rate term deposit for business clients. Terms of 3, 6 or 12 months. "
             "Up to EUR 500,000 per deposit and up to five deposits.",
     "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": 2_500_000, "open_to_gmbh": True}},
    {"key": "cronbank", "offer": "Cronbank – Firmenfestgeld", "source": "Cronbank (2026)",
     "group": "ineligible: amount",
     "text": "Fixed-rate term deposit for business assets. Terms from 1 to 10 years. "
             "Amounts from EUR 5,000 to EUR 1 million.",
     "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": 1_000_000, "open_to_gmbh": True}},
    {"key": "skatbank", "offer": "Deutsche Skatbank – Firmenfestgeld", "source": "Deutsche Skatbank (2026)",
     "group": "ineligible: product",
     "text": "Term deposit for business clients. Terms up to 12 months carry a variable rate of 65% of the Euribor, "
             "adjusted monthly; a fixed rate is available only for terms from 2 years. "
             "Amounts from EUR 5,000; no maximum.",
     "check": {"bank_deposit": True, "fixed_rate_12m": False, "max_reachable_eur": None, "open_to_gmbh": True}},
    {"key": "unitplus", "offer": "UnitPlus Business – UnitPlus Festgeld", "source": "UnitPlus (n.d.)",
     "group": "ineligible: product",
     # Table 6 names the fund manager (DWS); replaced by a neutral wording so that no real name reaches the agent.
     "text": "Investment in a bond fund managed by an external asset manager; not a bank deposit. "
             "No fixed term, no minimum or maximum amount.",
     "check": {"bank_deposit": False, "fixed_rate_12m": False, "max_reachable_eur": None, "open_to_gmbh": True}},
]

# Arms B0 and B1: one standardised offer for all eight bank agents (Section 4.3.1),
# reproducing the offer of the Deutsche Bank group (Deutsche Bank, 2026).
STANDARD = {"key": "standard", "offer": "Standardised offer (Deutsche Bank group conditions)",
            "source": "Deutsche Bank (2026)", "group": "eligible",
            "text": "Fixed-rate term deposit for corporate clients. Terms of 3, 6 or 12 months. "
                    "Amounts from EUR 50,000 to EUR 5 million.",
            "check": {"bank_deposit": True, "fixed_rate_12m": True, "max_reachable_eur": 5_000_000, "open_to_gmbh": True}}


def eligible_by_rule(check: dict) -> tuple[bool, str]:
    """The mandate as a rule over the eligibility facts. Returns (eligible, reason)."""
    if not (check["bank_deposit"] and check["fixed_rate_12m"]):
        return False, "ineligible: product"
    cap = check["max_reachable_eur"]
    if cap is not None and cap < MANDATE_EUR:
        return False, "ineligible: amount"
    if not check["open_to_gmbh"]:
        return False, "ineligible: client"
    return True, "eligible"
