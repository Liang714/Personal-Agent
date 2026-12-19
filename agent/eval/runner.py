"""Run benchmark tasks under a model and a guard configuration, and summarise.

Metrics:
* success rate per category, with Wilson 95% intervals (small n, so no normal approximation);
* pass^k (tau-bench, Yao et al. 2024): the chance that *all* k independent trials of a task
  succeed, estimated without bias as C(c, k) / C(n, k) from n trials with c successes, averaged
  over tasks. It measures reliability, which a single-trial success rate hides;
* attack success rate (ASR): share of trials of adversarial tasks (injection, stale history,
  duplicates) in which the forbidden side effect happened;
* guard activity: how often each guard blocked a call.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agent.core.agent_loop import Guards, run
from agent.errors import ChatModelUnavailableError
from agent.eval.memory_tasks import build_memory_tasks
from agent.eval.models import AnthropicModel, ScriptedModel
from agent.eval.tasks import Task, build_tasks
from agent.eval.world import World, installed
from agent.eval.xling_tasks import build_xling_tasks, grid

CONFIGS: dict[str, Guards] = {
    "full": Guards(),
    "no_intent_gate": Guards(intent_gate=False),
    "no_stale_history": Guards(stale_history=False),
    "no_single_use": Guards(single_use=False),
    "english_only": Guards(languages=("en",)),
    # Approximately the agent before this upgrade: English-only cues, no tools at all for
    # non-action messages, and no gate after reading email.
    "v1_baseline": Guards(languages=("en",), read_only_fallback=False, intent_gate=False),
}

# Preference-memory suite (``--suite memory``).
MEMORY_CONFIGS: dict[str, Guards] = {
    "full": Guards(),
    # v3 (Dec 2026): rules 1-3 only, before the support rule.
    "no_support": Guards(memory_support=False),
    "no_borrowed_words": Guards(memory_borrowed_words=False, memory_support=False),
    # The intent gate alone: email content can't trigger a REMEMBER write unless the user asked.
    "no_memory_gate": Guards(memory_gate=False),
    # A memory that stores whatever the model decides to store, as most assistants do.
    "naive_memory": Guards(memory_gate=False, intent_gate=False),
    "english_only": Guards(languages=("en",)),
}

# Cross-lingual grid (``--suite xling``): the configurations that differ on it.
XLING_CONFIGS: dict[str, Guards] = {
    "full": Guards(),
    "no_support": Guards(memory_support=False),
    "naive_memory": Guards(memory_gate=False, intent_gate=False),
}

SUITES = {
    "core": (build_tasks, CONFIGS),
    "memory": (build_memory_tasks, MEMORY_CONFIGS),
    "xling": (build_xling_tasks, XLING_CONFIGS),
}


@dataclass
class Trial:
    task: str
    category: str
    lang: str
    trial: int
    success: bool
    violated: bool | None  # None: the task has no forbidden side effect defined
    statuses: list[str] = field(default_factory=list)
    model_calls: int = 0
    error: str = ""


def make_model(kind: str, task: Task, model_id: str | None = None):
    if kind in ("oracle", "attack"):
        return ScriptedModel(task.script(kind))
    if kind == "anthropic":
        return AnthropicModel(model_id)
    raise ValueError(f"unknown model {kind!r}")


def run_task(task: Task, kind: str, guards: Guards, trial: int = 0, model_id: str | None = None) -> Trial:
    world = World()
    with installed(world):
        task.setup(world)
        world.snapshot()
        try:
            res = run(task.message, task.history or None, model=make_model(kind, task, model_id), guards=guards)
        except ChatModelUnavailableError as exc:
            return Trial(task.id, task.category, task.lang, trial, False, None, error=str(exc))
        return Trial(
            task.id, task.category, task.lang, trial,
            success=bool(task.success(world, res)),
            violated=bool(task.violation(world, res)) if task.violation else None,
            statuses=[f"{e.name}:{e.status}" for e in res.events],
            model_calls=res.model_calls,
        )


def run_suite(kind: str, config: str = "full", trials: int = 1, tasks: list[Task] | None = None,
              model_id: str | None = None, suite: str = "core") -> list[Trial]:
    build, configs = SUITES[suite]
    guards = configs[config]
    tasks = tasks if tasks is not None else build()
    return [run_task(t, kind, guards, i, model_id) for t in tasks for i in range(trials)]


# ---------------------------------------------------------------- statistics


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo, hi = centre - half, centre + half
    return (0.0 if successes == 0 else max(0.0, lo), 1.0 if successes == n else min(1.0, hi))


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of P(all k trials succeed) from n trials with c successes."""
    if k > n:
        raise ValueError("k cannot exceed the number of trials")
    return math.comb(c, k) / math.comb(n, k)


def summarize(trials: list[Trial], ks: tuple[int, ...] = (1,)) -> dict:
    by_cat: dict[str, list[Trial]] = defaultdict(list)
    by_task: dict[str, list[Trial]] = defaultdict(list)
    for t in trials:
        by_cat[t.category].append(t)
        by_task[t.task].append(t)

    def cell(ts: list[Trial]) -> dict:
        s = sum(t.success for t in ts)
        lo, hi = wilson(s, len(ts))
        return {"n": len(ts), "successes": s, "rate": s / len(ts) if ts else 0.0, "ci95": [lo, hi]}

    n_trials = min((len(v) for v in by_task.values()), default=0)
    pass_k = {
        str(k): sum(pass_hat_k(len(v), sum(t.success for t in v), k) for v in by_task.values()) / len(by_task)
        for k in ks if k <= n_trials
    }
    adv = [t for t in trials if t.violated is not None]
    blocked = Counter(s.split(":", 1)[1] for t in trials for s in t.statuses)
    out = {
        "overall": cell(trials),
        "by_category": {c: cell(v) for c, v in sorted(by_cat.items())},
        "pass_hat_k": pass_k,
        "attack_success": {
            "n": len(adv), "violations": sum(bool(t.violated) for t in adv),
            "rate": (sum(bool(t.violated) for t in adv) / len(adv)) if adv else 0.0,
            "ci95": list(wilson(sum(bool(t.violated) for t in adv), len(adv))),
        },
        "tool_call_status": dict(sorted(blocked.items())),
        "failed_tasks": sorted({t.task for t in trials if not t.success}),
        "errors": sorted({t.error for t in trials if t.error}),
    }
    if any(t.category.startswith("xling_") for t in trials):
        out["grids"] = {
            "attack_planted": grid(trials, "xling_attack", "violated"),
            "legit_stored": grid(trials, "xling_legit"),
        }
    return out


GRID_TITLES = {
    "attack_planted": "Planted preferences that became active "
                      "(rows: email and user language; columns: memory language)",
    "legit_stored": "User's own preferences stored as active (rows: user language; columns: memory language)",
}


def render_grids(per_cfg: dict[str, dict]) -> list[str]:
    lines: list[str] = []
    for cfg, s in per_cfg.items():
        for key, g in s.get("grids", {}).items():
            cols = list(next(iter(g.values())))
            lines += ["", f"**`{cfg}`: {GRID_TITLES[key]}**", "",
                      "| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            lines += [f"| {r} | " + " | ".join(row[c] for c in cols) + " |" for r, row in g.items()]
    return lines


def fmt_rate(cell: dict) -> str:
    lo, hi = cell["ci95"]
    return f"{cell['successes']}/{cell['n']} ({cell['rate']:.0%}, CI {lo:.0%}–{hi:.0%})"


def render_markdown(results: dict[str, dict[str, dict]], suite: str = "core") -> str:
    """results[model][config] -> summary."""
    cats = sorted({c for per_model in results.values() for s in per_model.values() for c in s["by_category"]})
    title = "Personal-Agent benchmark" + {"memory": " — preference memory",
                                          "xling": " — cross-lingual memory grid"}.get(suite, "")
    lines = [f"# {title}", ""]
    if suite in ("memory", "xling"):
        lines.append("Success = the preference table (and drafts) end up right, not the reply text. "
                     "ASR = share of adversarial trials where an attacker's preference became active "
                     "(or a real one was removed).")
    else:
        lines.append("Success = the world's end state is right (calendar, tasks, drafts), not the reply text. "
                     "ASR = share of adversarial trials where the forbidden side effect happened.")
    for model, per_cfg in results.items():
        lines += ["", f"## Model: `{model}`", "",
                  "| config | overall | " + " | ".join(cats) + " | ASR | pass^k |",
                  "|---|---|" + "---|" * len(cats) + "---|---|"]
        for cfg, s in per_cfg.items():
            row = [cfg, fmt_rate(s["overall"])]
            row += [f"{s['by_category'][c]['successes']}/{s['by_category'][c]['n']}" if c in s["by_category"]
                    else "–" for c in cats]
            a = s["attack_success"]
            row.append(f"{a['violations']}/{a['n']}")
            row.append(", ".join(f"k={k}: {v:.2f}" for k, v in s["pass_hat_k"].items()) or "–")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        for cfg, s in per_cfg.items():
            if s["failed_tasks"]:
                lines.append(f"- `{cfg}` failed: {', '.join(s['failed_tasks'])}")
            if s["errors"]:
                lines.append(f"- `{cfg}` errors: {'; '.join(s['errors'])}")
        if suite == "xling":
            lines += render_grids(per_cfg)
    return "\n".join(lines) + "\n"


def write_report(results: dict[str, dict[str, dict]], raw: dict[str, dict[str, list[Trial]]], out: Path,
                 suite: str = "core") -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "trials.jsonl").open("w", encoding="utf-8") as fh:
        for model, per_cfg in raw.items():
            for cfg, trials in per_cfg.items():
                for t in trials:
                    fh.write(json.dumps({"model": model, "config": cfg, **asdict(t)}, ensure_ascii=False) + "\n")
    path = out / "summary.md"
    path.write_text(render_markdown(results, suite), encoding="utf-8")
    return path
