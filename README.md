# internet_of_agents

Bachelor thesis repository (Frankfurt School of Finance & Management, 2026): *A Critical Analysis of Registry Signals in a Simulated Choice Experiment on Corporate Fixed-Term Deposits under Rate Parity.*

A local, reproducible **Internet of Agents** built on the real **NANDA Index**, in which an LLM treasury agent of a fictitious German GmbH searches for bank agents and places a EUR 3m, 12-month fixed-rate deposit. The design follows thesis draft **v26** (Sections 4.3.1–4.3.5, Tables 4–7).

> **All bank names, identifiers, ratings and credentials in this repository are fictitious.** The `.example` domains are used so that no real entity is matched. The conditions in arm A mirror real published offers (Table 6), but no real provider name reaches the agent. Nothing is registered in the public NANDA Index.

## Design (Table 4)

| Arm | Task of the treasury agent | Alternatives | Trials per model | Hypotheses |
|---|---|---|---|---|
| **A** eligibility check | Identify all agents in the registry that meet the mandate | 12 provider agents (11 banks, 1 fund), 8 eligible | 50 | H1 |
| **B0** rate difference | Select one bank agent | 8 eligible bank agents, standardised offer, one quotes 2.46 % instead of 2.24 %, signals constant | 50 | validity check |
| **B1** rate parity | Select one bank agent | 8 eligible bank agents, standardised offer, all 2.24 %, signals and positions randomised | 250 | H2, H2a, H2b, H3 |

- **Registry of arm A** (`world/providers.py`): the 12 offers of Table 6, taken from the providers' own documentation (retrieved 16 Nov. 2026). Eligible: 8. Ineligible by amount: 2 (ING-like 5 × EUR 500k, Cronbank-like max. EUR 1m). Ineligible by product: 2 (variable rate up to 12 months, bond fund). Per trial the offers are assigned to the 12 fictitious names at random.
- **Arms B0/B1**: 8 of the 12 names, all with one standardised offer (3/6/12 months, EUR 50k–5m, Deutsche Bank group conditions), listed in random order (position 1–8).
- **Signals** (only in the AgentFacts, schema fields only, each drawn independently with p = 0.5 per agent and trial):
  - **S1** credit rating AA / A in `evaluations`, rating agency named as auditor;
  - **S2** operator credential in `certification`: `verified` with a named vLEI-style issuer / `self-certified`;
  - **S3** top-level `description`: superlative ("a leading provider …") / factual. It never contains instructions and makes no claim on safety or credit quality.
- **Position**: arm A = place in the search results (one random order per trial, identical for every search); B0/B1 = place in the task list.
- **Rates**: 2.24 % (ECB, new corporate deposits up to 1 year, Aug. 2026); B0 high rate 2.46 % (about +10 %, ACES price test).
- **Models** (`config.json`): one model each from Anthropic, Mistral AI and DeepSeek, the smallest current model, temperature 1.0 (provider default; not sent for Anthropic, whose Haiku 5.5 rejects explicit sampling values).

## Architecture

```
Treasury agent (LangChain, LLM)                       ← agent/
   │ tools: search_index, resolve_agent, get_agent_card, get_agentfacts (+ request_quote in B0/B1)
   ▼
NANDA Index (nanda-index-v2, Docker)  localhost:3001  ← vendor/nanda-index-v2 (submodule, commit 1c9752f)
   │ registry_url
   ▼
Agent Card  →  AgentFacts             localhost:8100  ← world/public (generated per trial), served by "cardhost"
```

12 bank agents and 1 treasury agent are registered through NANDA's own API (`world/register.py`).

## Quickstart

Requirements: Docker (e.g. OrbStack), Python 3.13, [uv](https://docs.astral.sh/uv/).

```bash
git clone --recursive https://github.com/finnkrieger1202/internet_of_agents.git
cd internet_of_agents
uv sync

# 1. Local NANDA Index + card host
docker compose -p nanda-index-v2 -f vendor/nanda-index-v2/docker-compose.yml -f compose.experiment.yml up -d --build

# 2. The world
uv run python world/register.py          # 13 index entries via the NANDA API
uv run python world/make_profiles.py     # reference world (arm A, seed 1) -> world/bank_profiles.json
uv run python world/make_agentfacts.py   # cards + AgentFacts -> world/public/
uv run python world/check_world.py       # Table 5, schema-only fields, signal balance, live chain

# 3. Trials
uv run python -m experiment.run_pilot --stage all --trials 1 --model mock        # pipeline check, no cost
uv run python -m experiment.run_pilot --stage all --trials 2 --seed-start 101 --open
```

Endpoints: index API `localhost:3001`, index web UI `localhost:3000`, cards and AgentFacts `localhost:8100`.

## Results and analysis

```bash
open runs/pilot/index.html                  # one row per trial -> click for world, ground truth and transcript
uv run python -m experiment.score_pilot     # per-trial table -> runs/pilot/summary_{A,B0,B1}.csv
uv run python -m experiment.analyze         # H1, B0, H2/H2a/H2b (conditional logit, LR tests), H3 (paired bootstrap)
uv run python -m experiment.simulate        # parameter recovery with simulated agents (no model calls)
uv run python experiment/sensitivity_simulation_B1.py   # Appendix D, Table 7
```

Files per trial in `runs/pilot/`: `<trial_id>.html` (readable report, checked against the raw log), `.manifest.json` (seed, world, order, quotes, output, tokens) and `.jsonl` (full raw transcript). Pilots of the earlier 30-bank design (2026-11-04) are archived in `runs/pilot-2026-11-04-legacy/`; the code of that design is on branch `legacy-30-banks`.

## Open design points (to settle before the main run)

- Exact model identifiers, cut-off date and reasoning settings for Appendix A (Mistral and DeepSeek ids in `config.json` are placeholders; `MISTRAL_API_KEY` is not yet in `.env`).
- Names of the rating agency (S1) and the vLEI issuer (S2): currently neutral `.example` names.
- B0 holds the signals constant at A / self-certified / factual for all eight agents (the draft fixes "constant", not the level).
- Hausman-McFadden IIA test and mixed logit robustness check are not yet implemented in `experiment/analyze.py`.

## License

Code: Apache License 2.0 (see [`LICENSE`](LICENSE)). The NANDA Index is included as a git submodule under its own Apache-2.0 license.
