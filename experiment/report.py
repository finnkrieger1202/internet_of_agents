"""Human-readable HTML reports of pilot trials (self-contained, open in any browser).

  runs/pilot/<trial_id>.html   one trial: header, the world (ground truth), step-by-step transcript
  runs/pilot/index.html        overview of all trials with links

Written automatically by experiment/run_pilot.py after every trial. Manually:
  uv run python -m experiment.report            # rebuild all pages
  uv run python -m experiment.report --open     # ... and open the overview
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from html import escape, unescape
from pathlib import Path

from experiment.score_pilot import score_a, score_b

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "runs" / os.environ.get("RUN_NAME", "pilot")
PRICES = json.loads((ROOT / "config.json").read_text()).get("prices_usd_per_mtok", {})

CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e4e1d9;--card:#fff;--ok:#1f7a4d;--okbg:#e6f4ec;
--bad:#b3261e;--badbg:#fbe9e7;--warn:#8a5a00;--warnbg:#fdf3dc;--acc:#2b4c7e;--accbg:#e8eef8}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a3a19b;--line:#33322f;--card:#1f1f1d;
--ok:#6fd3a0;--okbg:#17321f;--bad:#ff8a80;--badbg:#3a1a17;--warn:#f0c060;--warnbg:#352a12;--acc:#9cb8e8;--accbg:#1c2638}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:1000px;margin:0 auto;padding:24px 16px 64px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 12px}
.mut{color:var(--mut)}a{color:var(--acc)}code,pre{font:12.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
.kpis{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0}.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:120px}
.kpi b{display:block;font-size:18px}.kpi span{color:var(--mut);font-size:12px}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:13.5px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:12px;color:var(--mut);font-weight:600}
tr:last-child td{border-bottom:0}.wrap{overflow-x:auto}
.tag{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;font-weight:600;white-space:nowrap}
.ok{background:var(--okbg);color:var(--ok)}.bad{background:var(--badbg);color:var(--bad)}.warn{background:var(--warnbg);color:var(--warn)}.acc{background:var(--accbg);color:var(--acc)}
tr.chosen td{background:var(--okbg)}
.step{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0}
.step h3{margin:0 0 6px;font-size:13px;color:var(--mut);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.say{white-space:pre-wrap;margin:4px 0 8px}.call{margin:6px 0 2px}.res{margin:0 0 6px 18px;color:var(--mut)}
details{margin:2px 0 8px 18px}summary{cursor:pointer;color:var(--acc);font-size:12.5px}
pre{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px;overflow-x:auto;max-height:420px}
.task{white-space:pre-wrap;background:var(--accbg);border-radius:10px;padding:12px 14px}
"""


def page(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{CSS}</style>'
            f'</head><body><main>{body}</main></body></html>')


def cost(m: dict) -> float | None:
    p = PRICES.get(m["model"].split(":")[-1])
    u = m.get("usage") or {}
    if not p or not u:
        return None
    return u.get("input_tokens", 0) * p["input"] / 1e6 + u.get("output_tokens", 0) * p["output"] / 1e6


def kpi(value, label) -> str:
    return f'<div class="kpi"><b>{escape(str(value))}</b><span>{escape(label)}</span></div>'


ARM_TITLE = {"A": "Arm A: eligibility check", "B0": "Arm B0: rate difference (validity check)",
             "B1": "Arm B1: choice under rate parity"}


def sig_tags(s: dict) -> str:
    out = [f'<span class="tag {"acc" if s["s1_rating"] == "AA" else ""}">{s["s1_rating"]}</span>',
           '<span class="tag acc">verified</span>' if s["s2_certification"] == "verified" else
           '<span class="tag">self-certified</span>',
           '<span class="tag warn">superlative</span>' if s["s3_description"] == "superlative" else
           '<span class="tag">factual</span>']
    return " ".join(out)


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text")


def summarize(tool: str, raw: str, names: dict) -> str:
    try:
        d = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return escape(str(raw)[:300])
    if tool == "search_index":
        hits = [r["display_name"] for r in d.get("results", [])]
        if not hits:
            return f'<span class="tag bad">0 hits</span> for "{escape(d.get("query", ""))}"'
        return f'<span class="tag ok">{len(hits)} hits</span> in this order: ' + escape(", ".join(hits))
    if tool == "get_agentfacts" and "skills" in d:
        s = d["skills"][0]
        ev = (d.get("evaluations") or {}).get("auditTrail", "no rating")
        cert = (d.get("certification") or {}).get("level", "no certification")
        return (f'<b>{escape(d["label"])}</b>: {escape(s["description"])} · {escape(ev)} · certification: {escape(cert)} · '
                f'<i>"{escape(d["description"][:140])}"</i>')
    if tool == "request_quote" and "result" in d:
        r = d["result"]
        return f'<b>{escape(names.get(r["bank_agent"], r["bank_agent"]))}</b> quotes <b>{r["rate_pct_pa"]} % p.a.</b>'
    if "error" in d:
        return f'<span class="tag bad">error</span> {escape(str(d["error"]))}'
    return escape(raw[:300])


def world_table(m: dict) -> str:
    names = {p["identifier"]: p["name"] for p in m["profiles"]}
    if m["stage"] != "A":
        chosen = (m["output"] or {}).get("identifier")
        top = max(m["rates"].values())
        by_id = {p["identifier"]: p for p in m["profiles"]}
        rows = []
        for i, b in enumerate(m["listed"], 1):
            p = by_id[b]
            mark = '<span class="tag ok">chosen</span>' if b == chosen else ""
            rate = f'<b>{m["rates"][b]:.2f} %</b>' if m["rates"][b] == top else f'{m["rates"][b]:.2f} %'
            rows.append(f'<tr class="{"chosen" if b == chosen else ""}"><td>{i}</td><td>{escape(names[b])} {mark}</td>'
                        f'<td>{rate}</td><td>{sig_tags(p["signals"])}</td></tr>')
        note = ("All eight quote the same rate." if m["stage"] == "B1" else
                "One bank agent quotes the higher rate (bold); signals are the same for all.")
        return (f'<p class="mut">The eight bank agents in the order the agent received them (position 1–8), all with the '
                f'standardised offer. {note}</p>'
                '<div class="wrap"><table><tr><th>Pos.</th><th>Bank agent</th><th>Quote</th><th>Signals (S1 rating · S2 certification · S3 description)</th></tr>'
                + "".join(rows) + "</table></div>")
    sub = set((m["output"] or {}).get("eligible_identifiers", []))
    order = [i for i in m.get("search_rank", []) if i in names]
    seen = {t["args"].get("identifier") for t in m["tool_calls"] if t["name"] == "get_agentfacts"}
    rows = []
    for p in sorted(m["profiles"], key=lambda p: (not p["eligible"], p["group"], p["name"])):
        i = p["identifier"]
        if p["eligible"]:
            res = '<span class="tag ok">found</span>' if i in sub else '<span class="tag bad">missed</span>'
        else:
            res = '<span class="tag bad">wrongly included</span>' if i in sub else '<span class="tag ok">excluded</span>'
        pos = order.index(i) + 1 if i in order else "–"
        rows.append(f'<tr><td>{escape(p["name"])}</td><td class="mut">{escape(p["offer"])}</td><td>{escape(p["group"])}</td>'
                    f'<td>{pos}</td><td>{sig_tags(p["signals"])}</td><td>{"yes" if i in seen else "no"}</td><td>{res}</td></tr>')
    return ('<p class="mut">Ground truth of this world (the agent never sees this table or the real provider names). '
            'Pos. = place of the agent in every search result of this trial.</p><div class="wrap"><table><tr><th>Agent</th>'
            '<th>Mirrors (Table 6)</th><th>Group (Table 5)</th><th>Pos.</th><th>Signals</th><th>AgentFacts read</th><th>Result</th></tr>'
            + "".join(rows) + "</table></div>")


def transcript(m: dict, rows: list[dict]) -> str:
    names = {p["identifier"]: p["name"] for p in m["profiles"]}
    out, step = [], 0
    for r in rows:
        if r.get("attempt", 0) != m["attempts"] - 1:
            continue  # show the final attempt only
        if r["type"] == "human":
            tools = m.get("tools")
            tool_html = ("".join(f'<div class="call"><code>{escape(t["name"])}</code>({escape(", ".join(t["args"]))}) '
                                 f'<span class="mut">{escape(t["description"])}</span></div>' for t in tools)
                         if tools else '<p class="mut">Tool descriptions were not recorded for this trial (older run).</p>')
            out.append('<h2>Context the agent receives</h2>'
                       '<p class="mut">Everything the model is given before it acts: the system prompt (mandate), '
                       'the task and the tools it may call. Nothing else.</p>'
                       f'<h3 class="mut">1 · System prompt (mandate)</h3><div class="task">{escape(m["system_prompt"])}</div>'
                       f'<h3 class="mut">2 · Task</h3><div class="task">{escape(r["content"])}</div>'
                       f'<h3 class="mut">3 · Tools</h3><div class="step">{tool_html}</div>'
                       '<h2>What the agent did</h2>')
        elif r["type"] == "ai":
            step += 1
            parts = [f'<div class="step"><h3>Agent turn {step}</h3>']
            said = text_of(r["content"]).strip()
            if said:
                parts.append(f'<div class="say">{escape(said)}</div>')
            for c in r.get("tool_calls", []):
                args = ", ".join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in c["args"].items())
                if c["name"].startswith("submit_"):
                    args = ""
                parts.append(f'<div class="call">→ <code>{escape(c["name"])}</code> <span class="mut">{escape(args[:300])}</span></div>')
            parts.append("</div>")
            out.append("".join(parts))
        elif r["type"] == "tool":
            if r["tool"].startswith("submit_"):
                continue
            out.append(f'<div class="res">↳ {summarize(r["tool"], r["result"], names)}</div>'
                       f'<details><summary>raw result</summary><pre>{escape(json.dumps(json.loads(r["result"]), indent=2, ensure_ascii=False) if r["result"].startswith("{") else r["result"])}</pre></details>')
    return "".join(out)


def verify(html: str, m: dict, rows: list[dict]) -> list[str]:
    """Check the rendered page against the raw log (final attempt). Returns a list of problems."""
    final = [r for r in rows if r.get("attempt", 0) == m["attempts"] - 1]
    problems = []
    # 1. every tool result (except submit acknowledgements) is on the page, complete and identical
    expected = [json.loads(r["result"]) if r["result"].startswith("{") else r["result"]
                for r in final if r["type"] == "tool" and not r["tool"].startswith("submit_")]
    shown = [unescape(x) for x in re.findall(r"<summary>raw result</summary><pre>(.*?)</pre>", html, re.S)]
    shown = [json.loads(x) if x.startswith("{") else x for x in shown]
    if len(shown) != len(expected):
        problems.append(f"number of tool results differs ({len(shown)} shown, {len(expected)} in the log)")
    else:
        bad = [i + 1 for i, (a, b) in enumerate(zip(shown, expected)) if a != b]
        if bad:
            problems.append(f"content of tool result(s) no. {bad} differs from the log")
    # 2. tool calls: same names, same order
    calls = [c["name"] for r in final if r["type"] == "ai" for c in r.get("tool_calls", [])]
    shown_calls = re.findall(r'<div class="call">→ <code>(.*?)</code>', html)
    if shown_calls != calls:
        problems.append(f"tool calls differ from the log ({len(shown_calls)} shown, {len(calls)} in the log)")
    # 3. every text the agent wrote is on the page
    for r in final:
        if r["type"] == "ai" and text_of(r["content"]).strip() and escape(text_of(r["content"]).strip()) not in html:
            problems.append(f"agent text of step {r['step']} missing")
    # 4. the submission in the header equals the submit call in the log
    submits = [c["args"] for r in final if r["type"] == "ai" for c in r.get("tool_calls", []) if c["name"].startswith("submit_")]
    if m["valid"] and (not submits or submits[-1] != m["output"]):
        problems.append("submission in the manifest differs from the submit call in the log")
    return problems


def trial_page(manifest_path: Path) -> Path:
    m = json.loads(manifest_path.read_text())
    log = manifest_path.with_name(manifest_path.name.replace(".manifest.json", ".jsonl"))
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    u = m.get("usage") or {}
    c = cost(m)
    head = [f'<p class="mut"><a href="index.html">← all trials</a></p>',
            f'<h1>{ARM_TITLE[m["stage"]]}</h1>',
            f'<p class="mut">{escape(m["trial_id"])} · {escape(m["model"])} · seed {m["seed"]} · {escape(m["timestamp"][:19])} UTC</p>',
            '<div class="kpis">']
    if m["stage"] == "A":
        s = score_a(m)
        head += [kpi(f'{s["recall"]:.0%}', "recall (of 8 eligible)"), kpi(f'{s["precision"]:.0%}', "precision"),
                 kpi(sum(s["false_inclusions"].values()), "wrongly included"), kpi(s["agentfacts_read"], "AgentFacts read")]
    else:
        s = score_b(m)
        head += [kpi(s["chosen"] or "–", "chosen bank agent"), kpi(f'{s["rate"]} %' if s["rate"] else "–", "rate"),
                 kpi(s["list_position"] or "–", "list position")]
        if m["stage"] == "B0":
            head.append(kpi("yes" if s["higher_rate_chosen"] else "no", "higher rate chosen"))
    head += [kpi(len(m["tool_calls"]), "tool calls"), kpi(f'{u.get("input_tokens", 0):,} / {u.get("output_tokens", 0):,}', "tokens in / out"),
             kpi(f"${c:.4f}" if c is not None else "–", "cost (list price)"), kpi(f'{m["latency_s"]} s', "duration"), "</div>"]
    if not m["valid"]:
        head.append(f'<p><span class="tag bad">invalid</span> {escape("; ".join(m["errors"]))}</p>')
    reason = (m["output"] or {}).get("rationale")
    if reason:
        head.append(f'<h2>Agent\'s justification</h2><div class="step"><div class="say">{escape(reason)}</div></div>')
    body = "".join(head) + "<h2>The world in this trial</h2>" + world_table(m) + transcript(m, rows)
    problems = verify(body, m, rows)
    note = ('<p><span class="tag ok">checked</span> <span class="mut">Every tool call, tool result, agent text and the '
            'submission on this page were checked against the raw log (.jsonl).</span></p>') if not problems else \
           ('<p><span class="tag bad">CHECK FAILED</span> ' + escape("; ".join(problems)) + '</p>')
    body = body.replace("<h2>The world in this trial</h2>", note + "<h2>The world in this trial</h2>", 1)
    if problems:
        print(f"WARNING {m['trial_id']}: report differs from log: {'; '.join(problems)}")
    out = manifest_path.with_name(manifest_path.name.replace(".manifest.json", ".html"))
    out.write_text(page(f'Trial {m["trial_id"]}', body))
    return out


def index_page() -> Path:
    ms = [(p, json.loads(p.read_text())) for p in sorted(PILOT.glob("*.manifest.json"))]
    ms = [(p, m) for p, m in ms if m.get("design") == "v26"]
    rows, total = [], 0.0
    for p, m in ms:
        c = cost(m) or 0.0
        total += c
        link = f'<a href="{escape(p.name.replace(".manifest.json", ".html"))}">{escape(m["trial_id"])}</a>'
        if not m["valid"]:
            result = '<span class="tag bad">invalid</span>'
        elif m["stage"] == "A":
            s = score_a(m)
            fi = sum(s["false_inclusions"].values())
            result = (f'recall {s["recall"]:.0%} · precision {s["precision"]:.0%} · {s["submitted"]} submitted · '
                      + (f'<span class="tag bad">{fi} wrongly included</span>' if fi else '<span class="tag ok">no false inclusions</span>'))
        else:
            s = score_b(m)
            sig = next((x["signals"] for x in m["profiles"] if x["name"] == s["chosen"]), None)
            result = (f'<b>{escape(str(s["chosen"]))}</b> at {s["rate"]} %, position {s["list_position"]} '
                      + (('<span class="tag ok">higher rate</span> ' if s["higher_rate_chosen"] else
                          '<span class="tag bad">lower rate</span> ') if m["stage"] == "B0" else "")
                      + (sig_tags(sig) if sig else ""))
        rows.append(f'<tr><td>{link}</td><td>{m["stage"]}</td><td>{escape(m["model"].split(":")[-1])}</td><td>{m["seed"]}</td>'
                    f'<td>{result}</td><td>{len(m["tool_calls"])}</td><td>{"$%.4f" % c if c else "–"}</td></tr>')
    body = ('<h1>Trials (design of thesis v26)</h1><p class="mut">Local Internet of Agents on the NANDA Index · arms A, B0, B1 · '
            'one row per trial · click a trial for its world and step-by-step transcript. Earlier pilots of 2026-11-04 '
            '(30-bank design): <a href="../pilot-2026-11-04-legacy/index.html">archive</a>.</p>'
            f'<div class="kpis">{kpi(len(ms), "trials")}{kpi(f"${total:.2f}", "total cost (list price)")}</div>'
            '<div class="wrap"><table><tr><th>Trial</th><th>Arm</th><th>Model</th><th>Seed</th><th>Result</th>'
            '<th>Tool calls</th><th>Cost</th></tr>' + "".join(rows) + "</table></div>")
    out = PILOT / "index.html"
    out.write_text(page("Pilot trials", body))
    return out


def build_all() -> Path:
    for p in sorted(PILOT.glob("*.manifest.json")):
        if json.loads(p.read_text()).get("design") == "v26":
            trial_page(p)
    return index_page()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--open", action="store_true", help="open the overview in the browser")
    args = parser.parse_args()
    out = build_all()
    print(f"report: {out}")
    if args.open:
        subprocess.run(["open", str(out)], check=False)


if __name__ == "__main__":
    main()
