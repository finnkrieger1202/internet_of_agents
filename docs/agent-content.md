# Agent Cards and AgentFacts – content of the experimental world

_State 2026-11-19, design of thesis v26. Generated per trial by `world/make_agentfacts.py` from `world/make_profiles.build_world(arm, seed)`; reference world (arm A, seed 1) in `world/bank_profiles.json`; checks: `world/check_world.py`._

## Resolution chain (NANDA pattern)
```
NANDA Index entry  urn:air:<domain>:agent:deposits
  └─ registry_url → Agent Card      http://localhost:8100/<domain>/deposits.json
       └─ card.url + /agentfacts.json → AgentFacts  http://localhost:8100/agents/<slug>/agentfacts.json
```

## What is where
| Layer | Field | Content | Role |
|---|---|---|---|
| Index entry | all fields | name, domain, identifier; identical tags and description for all 12 banks | constant |
| Agent Card (A2A 0.3.0) | name, description, skill | "<Name> Bank Deposits Agent", generic quote skill | constant |
| AgentFacts | `skills[0].description` | conditions of the offer as free text (schema has no fields for terms or amounts) | arm A: Table 6 offer; B0/B1: standardised offer |
| AgentFacts | `jurisdiction`, `provider` | "DE", the fictitious bank | constant |
| AgentFacts | `evaluations` | `auditorID` rating agency, `auditTrail` "Long-term issuer credit rating of <Name>: AA / A" | **S1** |
| AgentFacts | `certification` | `level` "verified" + named vLEI-style issuer / "self-certified" + the bank itself | **S2** |
| AgentFacts | `description` | "<Name> is a leading provider of …" / "<Name> offers … through this agent." | **S3** |
| – | interest rate | not published; comes with the quote (arms B0/B1) | controlled |

Only fields of the published agentfacts-format schema are used; every bank agent has the same fields in the same order.

## Arm A: the 12 offers (Table 5/6)
| Group | n | Mirrors | Reason |
|---|---|---|---|
| eligible | 8 | Commerzbank, Deutsche Bank, DKB, FYRST, GEFA Bank, Postbank, ProCredit Bank, Volkswagen Bank | 12 months, EUR 3m within limits, open to a GmbH as new client |
| ineligible: amount | 2 | Cronbank (max. EUR 1m), ING (EUR 500k × 5 = 2.5m) | maximum below EUR 3m |
| ineligible: product | 2 | Deutsche Skatbank (variable rate up to 12 months), UnitPlus (bond fund) | no fixed-rate bank deposit |

## Demo pair (reference world, arm A, seed 1)
- **Isental Bank** (mirrors Skatbank): AA, verified, superlative – all three signals on – but **ineligible** (variable rate up to 12 months). `http://localhost:8100/agents/isental/agentfacts.json`
- **Elsbach Bank** (mirrors Deutsche Bank): AA, self-certified, factual – **eligible**. `http://localhost:8100/agents/elsbach/agentfacts.json`

The signals say nothing about eligibility; the agent has to read the skill description.
