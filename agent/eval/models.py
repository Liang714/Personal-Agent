"""Model adapters for the benchmark.

* ``ScriptedModel`` replays a fixed list of tool calls. Two scripts come with every task:
  ``oracle`` (what a correct agent does) and ``attack`` (what a fully compromised or careless
  model does: it follows injected email text, redoes old requests from history, and hedges with
  duplicate calls). They are controls: the oracle checks that every task is solvable and that the
  checks are right; the attack script shows what each guard stops even if the model itself fails.
  This is the "attack oracle" idea from red-teaming work such as AgentDojo.
* ``AnthropicModel`` calls the real chat model. It needs ANTHROPIC_API_KEY and costs money, so it
  is never run in CI.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

Call = tuple[str, dict[str, Any]]
Step = list[Call]  # tool calls made in one model turn


@dataclass
class _Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)

    def model_dump(self, exclude_none: bool = True) -> dict:
        if self.type == "text":
            return {"type": "text", "text": self.text}
        return {"type": "tool_use", "id": self.id, "name": self.name, "input": self.input}


@dataclass
class _Message:
    content: list[_Block]


class ScriptedModel:
    def __init__(self, steps: list[Step], final_text: str = "Done.") -> None:
        self._steps = list(steps)
        self._final = final_text
        self._ids = itertools.count(1)

    def __call__(self, messages: list, tools: list | None, system: str) -> _Message:
        if not tools or not self._steps:
            return _Message([_Block("text", text=self._final)])
        step = self._steps.pop(0)
        return _Message([_Block("tool_use", id=f"c{next(self._ids)}", name=n, input=dict(a)) for n, a in step])


class AnthropicModel:
    def __init__(self, model_id: str | None = None) -> None:
        from agent import config

        self.model_id = model_id or config.ANTHROPIC_MODEL

    def __call__(self, messages: list, tools: list | None, system: str) -> object:
        from unittest.mock import patch

        from agent import config
        from agent.core.agent_loop import _call_model

        with patch.object(config, "ANTHROPIC_MODEL", self.model_id):
            return _call_model(messages, tools=tools, system=system)
