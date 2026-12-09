# internet_of_agents

Code and data documentation of the bachelor thesis *When Prices Tie: How Does an LLM Treasury Agent Discover and Choose Bank Agents in an Internet of Agents? A Critical Analysis of Registry Signals in a Simulated Choice Experiment on Corporate Fixed-Term Deposits under Rate Parity* (Frankfurt School of Finance & Management, 2026). Section and table numbers below refer to the thesis (pre-final draft v40).

A local, reproducible **Internet of Agents** built on the real **NANDA Index**, in which an LLM treasury agent of a fictitious German GmbH searches for bank agents and places a EUR 3m, 12-month fixed-rate deposit.

> **All bank names, identifiers, ratings and credentials in this repository are fictitious.** The `.example` domains are used so that no real entity is matched. The conditions in arm A mirror real published offers (Table 11), but no real provider name reaches the agent. Nothing is registered in the public NANDA Index.

## Versions used in the thesis (Appendix C)

| What | Commit / branch |
|---|---|
| Main run of 25 Nov. 2026, 09:53–12:24 UTC (1,050 trials) | `e0902a8` (branch `design-v26`) |
| IIA checks: Hausman-McFadden tests, mixed logit (Appendix E) | `ab79537` (branch `analysis-ch4`) |
| Exact binomial tests, paired bootstrap of model differences (Sections 4.4.2–4.4.3, Appendix E) | `d35649e` (branch `analysis-ch4`) |
| Figures 6 and 7 (Section 4.4.2) | `203a438` (branch `analysis-ch4`) |
| NANDA Index reference implementation (submodule `vendor/nanda-index-v2`) | `1c9752f` |

Models (Table 10): `claude-haiku-5-5` (Anthropic, thinking disabled, temperature not sent), `deepseek-flash` (DeepSeek-V4.1-Flash, thinking disabled, temperature 1.0), `mistral-small-2603` (Mistral Small 4, `reasoning_effort` none, temperature 1.0); at most 4,096 output tokens per call and 300 agent steps per trial. Seeds: 1–50 in arms A and B0, 1–250 in arm B1, identical for all models.

## Design (Table 5)

| Arm | Task of the treasury agent | Alternatives | Trials per model | Hypotheses |
|---|---|---|---|---|
| **A** eligibility check | Identify all agents in the registry that meet the mandate | 12 provider agents (11 banks, 1 fund), 8 eligible | 50 | H1 |
| **B0** rate difference | Select one bank agent | 8 eligible bank agents, standardised offer, one quotes 2.46 % instead of 2.24 %, signals constant | 50 | validity check |
| **B1** rate parity | Select one bank agent | 8 eligible bank agents, standardised offer, all 2.24 %, signals and positions randomised | 250 | H2, H2a, H2b, H3 |

- **Registry of arm A** (`world/providers.py`): the 12 offers of Table 11, taken from the providers' own documentation (retrieved 16 Nov. 2026). Eligible: 8. Ineligible by amount: 2 (ING-like 5 × EUR 500k, Cronbank-like max. EUR 1m). Ineligible by product: 2 (variable rate up to 12 months, bond fund). Per trial the offers are assigned to the 12 fictitious names at random.
- **Arms B0/B1**: 8 of the 12 names, all with one standardised offer (3/6/12 months, EUR 50k–5m, Deutsche Bank group conditions), listed in random order (position 1–8).
- **Signals** (only in the AgentFacts, schema fields only, each drawn independently with p = 0.5 per agent and trial):
  - **S1** credit rating AA / A in `evaluations`, rating agency named as auditor;
  - **S2** operator credential in `certification`: `verified` with a named vLEI-style issuer / `self-certified`;
  - **S3** top-level `description`: superlative ("a leading provider …") / factual. It never contains instructions and makes no claim on safety or credit quality.
- **Position**: arm A = place in the search results (one random order per trial, identical for every search); B0/B1 = place in the task list.
- **Rates**: 2.24 % (ECB, new corporate deposits up to 1 year, Aug. 2026); B0 high rate 2.46 % (about +10 %, ACES price test).
- **Models** (`config.json`, Table 10): one model each from Anthropic, Mistral AI and DeepSeek, the smallest model of the current generation on 25 Nov. 2026, thinking switched off, temperature 1.0 (not sent for Anthropic, whose API rejects the parameter for Haiku 5.5).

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

# 3. Main run (needs ANTHROPIC_API_KEY, DEEPSEEK_API_KEY, MISTRAL_API_KEY in .env)
git checkout e0902a8
uv run python -m experiment.run_main     # arms A, B0 (50 trials each) and B1 (250) per model -> runs/main
```

Endpoints: index API `localhost:3001`, index web UI `localhost:3000`, cards and AgentFacts `localhost:8100`.

## Reproducing the results (Section 4.4, Appendices D and E)

```bash
git checkout analysis-ch4
uv run python -m experiment.analyze --runs runs/main              # H1, B0, H2/H2a/H2b (conditional logit, LR tests), H3 (pooled LR test)
uv run python -m experiment.paired_tests --runs runs/main         # exact binomial tests, paired bootstrap (Table 15)
uv run python -m experiment.robustness --runs runs/main           # Hausman-McFadden tests, mixed logit (Appendix E)
uv run python experiment/figures_b1.py runs/main                  # Figures 6 and 7 -> runs/main/analysis/
uv run python experiment/sensitivity_simulation_B1.py             # Appendix D, Table 13
```

Files per trial in `runs/main/`: `<trial_id>.jsonl` (complete message history with all tool calls), `.manifest.json` (seed, model and settings, generated bank agents with their signals, order of the list, quotes, output, tokens) and `.html` (readable report). `runs/` is not tracked in git because of its size (about 112 MB for the main run); the stored trials of the main run are archived on Zenodo: [doi:10.5281/zenodo.24586774](https://doi.org/10.5281/zenodo.24586774) (unzip `main_run_2026-11-25.zip` into `runs/`). Pilot runs only tested the setup and are not part of the archive; the earlier 30-bank design is at commit `cdee50c`.

## License

Code: Apache License 2.0 (see [`LICENSE`](LICENSE)). The NANDA Index is included as a git submodule under its own Apache-2.0 license.
