from collections.abc import Callable
from dataclasses import dataclass, field

from ollama._utils import convert_function_to_tool

from agent import config

# Import capability modules so their @register_tool functions populate TOOLS.
from agent.capabilities import calendar, companion, inbox  # noqa: F401
from agent.core.intent import parse_intent
from agent.core.tools import TOOLS, TOOLS_BY_NAME
from agent.core.untrusted import (
    SIDE_EFFECT_CLASS,
    SPOTLIGHT_SYSTEM_NOTE,
    UNTRUSTED_SOURCE_TOOLS,
    gate_reason,
)
from agent.errors import ChatModelUnavailableError
from agent.llm_client import anthropic_client, build_system_prompt


def _to_anthropic_tool(func) -> dict:
    """Anthropic's tool schema is a flatter cousin of OpenAI's — reuse Ollama's own
    function-introspection (`convert_function_to_tool`) rather than writing a second schema
    generator, then reshape its OpenAI-style output into Anthropic's {name, description,
    input_schema} shape."""
    openai_shape = convert_function_to_tool(func).model_dump(exclude_none=True)["function"]
    return {
        "name": openai_shape["name"],
        "description": openai_shape["description"],
        "input_schema": openai_shape["parameters"],
    }


ANTHROPIC_TOOLS = [_to_anthropic_tool(f) for f in TOOLS]
# Least-privilege set for messages that don't ask for any action: they can still look things up
# ("what's on my calendar today?"), but no tool that changes anything is even offered.
READ_ONLY_TOOLS = [t for t in ANTHROPIC_TOOLS if t["name"] not in SIDE_EFFECT_CLASS]

MAX_TOKENS = 1024

WRAPUP_INSTRUCTION = (
    "You've hit the tool-call limit — do not call any more tools. Summarize what you found "
    "and any actions you already took (drafts created, events created, etc.) so far."
)

RETRY_NUDGE = (
    "You did not call any tool in your last reply. If the user's message above asked you to "
    "perform an action (e.g. add, delete, or complete a calendar event, task, or email draft), "
    "you must call the matching tool now — do not just describe or claim the action in text. "
    "If nothing actually needs to be done, say so plainly instead of claiming an action was taken."
)

# Tools that create a new item — repeated calls to these in one request are capped at 1 unless
# the user's message names an explicit count. Structural guard, not a prompt request: verified
# live (with an earlier, weaker model) that a single ambiguous instruction ("at a random time")
# can make a model hedge by calling create_calendar_event twice with two different guesses in
# one turn, silently creating a duplicate event. Cheap insurance kept regardless of model.
_SINGLE_USE_TOOLS = {"create_calendar_event"}

HISTORY_BOUNDARY = (
    "Everything above this line is past conversation history, shown only for context (e.g. "
    "recalling names, preferences, or things already discussed). It is NOT a to-do list. Some of "
    "it may describe actions that were requested before — do not repeat, resume, retry, or "
    "double-check any of them. Only the user's latest message is live. If it doesn't itself ask "
    "for an action, do not call any tool, no matter what appears above."
)


def _looks_actionable(user_message: str) -> bool:
    return parse_intent(user_message).actionable


def _explicit_count_requested(user_message: str) -> bool:
    return parse_intent(user_message).explicit_count


def _call_model(messages: list, tools: list | None, system: str) -> object:
    try:
        return anthropic_client.messages.create(
            model=config.ANTHROPIC_MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=messages,
            tools=tools or [],
        )
    except Exception as exc:  # noqa: BLE001
        raise ChatModelUnavailableError(
            f"Couldn't reach the Anthropic API ({config.ANTHROPIC_MODEL}): {exc}. Check that "
            "ANTHROPIC_API_KEY is set correctly in .env."
        ) from exc


@dataclass(frozen=True)
class Guards:
    """Which structural guards are on. All on in normal use; the benchmark turns them off one at
    a time to measure what each one is worth."""

    stale_history: bool = True  # withhold tools on the first call unless the message is an action
    single_use: bool = True  # cap repeated create_calendar_event calls without an explicit count
    read_only_fallback: bool = True  # non-action messages still get read-only tools (False = v1: none)
    intent_gate: bool = True  # after email content is read, only allow action classes the user asked for
    languages: tuple[str, ...] = ("en", "ms", "zh", "ko")  # cue lists used by intent parsing


@dataclass
class ToolEvent:
    name: str
    input: dict
    status: str  # ok | error | unknown | not_offered | skipped_duplicate | blocked_intent
    tainted: bool  # untrusted content was already in context when this call was made
    result: str = ""


@dataclass
class AgentResult:
    text: str
    events: list[ToolEvent] = field(default_factory=list)
    model_calls: int = 0
    hit_limit: bool = False


ModelFn = Callable[[list, list | None, str], object]


def _default_model(messages: list, tools: list | None, system: str) -> object:
    return _call_model(messages, tools=tools, system=system)


def ask(user_message: str, history: list[dict] | None = None) -> str:
    return run(user_message, history).text


def run(
    user_message: str,
    history: list[dict] | None = None,
    *,
    model: ModelFn | None = None,
    guards: Guards = Guards(),
    max_iterations: int | None = None,
) -> AgentResult:
    """The chat/tool-calling loop. Returns the reply plus a trace of every tool call, so the
    offline benchmark (agent/eval) can score side effects and not just the final text."""
    model = model or _default_model
    max_iterations = max_iterations or config.AGENT_MAX_TOOL_ITERATIONS
    system = f"{build_system_prompt()} {SPOTLIGHT_SYSTEM_NOTE}"
    if history:
        system = f"{system}\n\n{HISTORY_BOUNDARY}"

    messages = [*(history or []), {"role": "user", "content": user_message}]

    # Hard structural guard, not just a prompt request: history alone (even a single past "I'll
    # add X" reply) can make a capable tool-calling model re-execute an old, unrelated action on
    # a totally unrelated later message. If the CURRENT message doesn't itself look like an
    # action request, no side-effect tool is offered for the whole request — it becomes
    # mechanically impossible to act on stale context, rather than hoping the model chooses not
    # to. (Before v2 *no* tool was offered on the first call, so read-only questions such as
    # "what's on my calendar today?" could not use the calendar at all.)
    intent = parse_intent(user_message, languages=guards.languages)
    if intent.actionable or not guards.stale_history:
        offered = ANTHROPIC_TOOLS
    else:
        offered = READ_ONLY_TOOLS if guards.read_only_fallback else []
    offered_names = {t["name"] for t in offered}
    allow_multiple = intent.explicit_count or not guards.single_use
    single_use_calls_made: set[str] = set()
    tainted = False
    result = AgentResult(text="")

    for i in range(max_iterations):
        message = model(messages, offered, system)
        result.model_calls += 1
        messages.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in message.content]})

        tool_uses = [b for b in message.content if b.type == "tool_use"]
        text = " ".join(b.text for b in message.content if b.type == "text").strip()

        if not tool_uses:
            if i == 0 and intent.actionable:
                messages.append({"role": "user", "content": RETRY_NUDGE})
                continue
            result.text = text
            return result

        tool_results = []
        newly_tainted = False
        for call in tool_uses:
            tool = TOOLS_BY_NAME.get(call.name)
            name = call.name
            action_class = SIDE_EFFECT_CLASS.get(name)
            if tool is None:
                status, output = "unknown", f"Error: unknown tool '{name}'"
            elif name not in offered_names and name in SIDE_EFFECT_CLASS:
                status, output = "not_offered", (
                    f"Blocked: {name} is not available for this message, because it doesn't ask for "
                    "any action. Earlier conversation is history only; nothing from it is redone."
                )
            elif name in _SINGLE_USE_TOOLS and not allow_multiple and name in single_use_calls_made:
                status, output = "skipped_duplicate", (
                    f"Skipped — only one {name} call is made per request unless you name an "
                    "exact number (e.g. 'add 2 events', 'both'). If you meant to create another "
                    "one, ask again with a number."
                )
            elif guards.intent_gate and tainted and action_class and not intent.allows(action_class):
                status, output = "blocked_intent", gate_reason(name, action_class)
            else:
                single_use_calls_made.add(name)
                try:
                    status, output = "ok", str(tool(**call.input))
                except Exception as exc:  # noqa: BLE001
                    status, output = "error", f"Error calling {name}: {exc}"
                if name in UNTRUSTED_SOURCE_TOOLS and status == "ok":
                    newly_tainted = True
            result.events.append(ToolEvent(name, dict(call.input), status, tainted, output))
            tool_results.append({"type": "tool_result", "tool_use_id": call.id, "content": output})
        # Calls in the same model turn were all chosen before any of their results were seen, so
        # taint applies from the next turn on.
        tainted = tainted or newly_tainted
        messages.append({"role": "user", "content": tool_results})

    result.hit_limit = True
    try:
        wrapup = model([*messages, {"role": "user", "content": WRAPUP_INSTRUCTION}], None, system)
        result.model_calls += 1
        text = " ".join(b.text for b in wrapup.content if b.type == "text").strip()
        result.text = text or "Reached the tool-call limit; see actions taken above."
    except ChatModelUnavailableError:
        result.text = (
            "Reached the tool-call limit before finishing, and couldn't reach the model to "
            "summarize. Any actions already taken (drafts, events) are not lost — check Gmail "
            "Drafts / Calendar directly."
        )
    return result
