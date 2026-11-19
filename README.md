# internet_of_agents

Bachelor thesis repository (Frankfurt School of Finance & Management, 2026): *When Prices Tie – How Does an LLM Treasury Agent Discover and Choose Bank Agents in an Internet of Agents?*

A local, reproducible **Internet of Agents** built on the real **NANDA Index**, in which an LLM treasury agent of a fictitious German Mittelstand company searches for banks and places a EUR 3m, 12-month fixed-term deposit. The experiment measures how the agent discovers banks (does it respect the mandate?) and how it chooses among banks that quote the same rate (which signals break the tie?).

> **All banks, companies, identifiers, ratings and LEIs in this repository are fictitious.** The `.example` domains and the `FICT00` LEI prefix are used so that no real entity is matched. Nothing is registered in the public NANDA Index.

## Architecture

```
Treasury agent (LangChain, LLM)                       ← agent/
   │ tools: search_index, resolve_agent, get_agent_card, get_agentfacts, request_quote (Stage B)
   ▼
NANDA Index (nanda-index-v2, Docker)  localhost:3001  ← vendor/nanda-index-v2 (submodule, pinned)
   │ registry_url
   ▼
Agent Card  →  AgentFacts             localhost:8100  ← world/public (generated), served by "cardhost"
```

- **30 bank agents + 1 treasury agent** are registered through NANDA's own API (`world/register.py`).
- **Exactly 10 banks are eligible** for the mandate; the other 20 each violate exactly one criterion (product, tenor, amount, client segment, German bank), many as realistic near misses. Ground truth: `world/bank_profiles.json`.
- **Signals** (randomized, balanced, only in the AgentFacts): S1 rating AA/A-, S2 verified operator vs. self-declared, S3 superlative vs. factual description; plus the position in the index result list.
- Details: [`docs/agent-content.md`](docs/agent-content.md).

## Quickstart

Requirements: Docker (e.g. OrbStack), Python 3.13, [uv](https://docs.astral.sh/uv/).

```bash
git clone --recursive https://github.com/finnkrieger1202/internet_of_agents.git
cd internet_of_agents
uv sync

# 1. Local NANDA Index + card host (raised rate limits for the local setup only)
docker compose -p nanda-index-v2 -f vendor/nanda-index-v2/docker-compose.yml -f compose.experiment.yml up -d --build

# 2. The world: index entries, ground truth, agent cards and AgentFacts
uv run python world/register.py          # 31 entries via the NANDA API
uv run python world/make_profiles.py     # assignment of criteria and signals (seed 1)
uv run python world/make_agentfacts.py   # cards + AgentFacts -> world/public/
uv run python world/check_world.py       # ground truth, balance, schema, live chain

# 3. Pilot (see "Running a pilot" below)
uv run python -m experiment.run_pilot --stage both --trials 2 --model mock
```

Endpoints: index API `localhost:3001`, index web UI `localhost:3000`, cards and AgentFacts `localhost:8100`. Pilot logs: `runs/pilot/<trial_id>.jsonl` (full transcript) and `<trial_id>.manifest.json` (seed, world, search order, quotes, output, tokens).

## Running a pilot

1. **Start Docker** (OrbStack). Index and card host restart by themselves (`restart: unless-stopped`);
   check with `docker ps` (four containers `nanda-index-v2-*`). If not running, run step 1 of the Quickstart.
2. **API key** in `.env` (git-ignored): `ANTHROPIC_API_KEY=sk-ant-...`
3. **Pipeline check without cost:** `uv run python -m experiment.run_pilot --stage both --trials 1 --model mock`
4. **Run trials** (model and parameters from `config.json`, default Claude Haiku 5.5):
   ```bash
   uv run python -m experiment.run_pilot --stage both --trials 5 --seed-start 100 --open
   uv run python -m experiment.run_pilot --stage B --trials 5 --seed-start 100 --model anthropic:claude-sonnet-5-5
   ```
   Each seed is one world; the same seed gives the same world, search order and quotes for every model.
5. **Look at the results:**
   ```bash
   uv run python -m experiment.score_pilot      # one row per trial -> runs/pilot/summary_A.csv, summary_B.csv
   uv run python -m experiment.analyze          # pre-registered RQ1-RQ3 (regressions from 20 trials per model)
   open runs/pilot/index.html                   # HTML overview -> click a trial for its world and transcript
   ```

Files per trial in `runs/pilot/`: `<trial_id>.html` (readable report: world, ground truth, step-by-step transcript),
`<trial_id>.manifest.json` (design and result: seed, ground truth, search order, rates, submission, tokens) and
`<trial_id>.jsonl` (full raw transcript, one line per message or tool result). `index.html` lists all trials.
The analysis can be checked without any model calls: `uv run python -m experiment.simulate recover` (parameter
recovery) and `uv run python -m experiment.simulate power` (power by number of trials).

## Status

Environment, stimuli, the treasury agent for both stages, position rotation (in the search tool, per trial and query), per-trial reassignment of profiles and signals, scripted bank quotes (Stage B: 5 banks at the top rate, 5 at `gap_bp` less; in-process, not yet separate A2A services), pilot runner and descriptive scoring are built. The top rate in `config.json` is a placeholder. Still to come: pilot with real models, pre-registration, main run.

## License

Code: Apache License 2.0 (see [`LICENSE`](LICENSE)). The NANDA Index is included as a git submodule under its own Apache-2.0 license.
