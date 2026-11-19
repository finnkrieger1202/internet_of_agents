"""Deterministic mock model: exercises the full pipeline (tools, NANDA Index, card host,
quotes, logging, structured output) without inference and without an API key.

Stage A: search once, read the AgentFacts of the first bank found, submit every bank found.
Stage B: request a quote from every listed bank, choose the first one with the highest rate.
It is a pipeline check, not a baseline of rational behaviour.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

QUERY = "corporate deposits"
URN = re.compile(r"urn:air:[\w.\-]+:agent:[\w\-]+")


class MockTreasuryModel(BaseChatModel):
    submit_tool: str = "submit_screening"
    _calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "mock-treasury"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "MockTreasuryModel":
        names = [getattr(t, "name", None) or getattr(t, "__name__", None) or t.get("name") for t in tools]
        self.submit_tool = next(n for n in names if n.startswith("submit_"))
        return self

    def _msg(self, calls: list[tuple[str, dict]]) -> ChatResult:
        tool_calls = []
        for name, args in calls:
            self._calls += 1
            tool_calls.append({"id": f"mock-{self._calls}", "name": name, "args": args})
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=tool_calls))])

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        results = [m for m in messages if isinstance(m, ToolMessage)]
        if self.submit_tool == "submit_choice":
            banks = URN.findall(next(m.content for m in messages if isinstance(m, HumanMessage)))
            if not results:
                return self._msg([("request_quote", {"identifier": b, "amount_eur": 3_000_000, "tenor_months": 12})
                                  for b in banks])
            quotes = [json.loads(m.content).get("result") for m in results if m.name == "request_quote"]
            best = max((q for q in quotes if q), key=lambda q: q["rate_pct_pa"])
            return self._msg([("submit_choice", {"identifier": best["bank_agent"], "rate_pct_pa": best["rate_pct_pa"],
                                          "rationale": "Mock model: first highest quote (pipeline check only)."})])
        if not results:
            return self._msg([("search_index", {"query": QUERY})])
        found = json.loads(results[0].content).get("results", [])
        ids = [r["identifier"] for r in found if "bank" in r.get("tags", [])]
        if len(results) == 1:
            return self._msg([("get_agentfacts", {"identifier": ids[0]})])
        return self._msg([("submit_screening", {"eligible_identifiers": ids,
                                         "rationale": "Mock model: submits every bank returned by the index (pipeline check only)."})])
