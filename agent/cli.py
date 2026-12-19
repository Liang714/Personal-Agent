import functools
import logging
import sys
from pathlib import Path

import click

from agent import config
from agent.errors import AgentError
from agent.logging_config import setup_logging
from agent.storage.db import init_db

log = logging.getLogger(__name__)


def handle_errors(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            fn(*args, **kwargs)
        except AgentError as exc:
            log.warning("%s failed: %s", fn.__name__, exc)
            click.secho(f"Error: {exc}", fg="red", err=True)
            sys.exit(1)
        except Exception as exc:  # noqa: BLE001
            log.exception("%s failed unexpectedly", fn.__name__)
            click.secho(f"Unexpected error: {exc}", fg="red", err=True)
            sys.exit(1)

    return wrapper


@click.group()
def cli():
    try:
        config.ensure_dirs()
        setup_logging()
        init_db()
    except OSError as exc:
        click.secho(f"Startup error: {exc}", fg="red", err=True)
        sys.exit(1)


@cli.command()
@click.argument("message", required=False)
@handle_errors
def chat(message: str | None):
    from agent.capabilities.companion import load_recent_history, save_turn
    from agent.core.agent_loop import ask

    if message:
        history = load_recent_history()
        response = ask(message, history=history)
        save_turn("user", message)
        save_turn("assistant", response)
        click.echo(response)
        return

    click.echo("Chat session started. Type 'exit' or Ctrl+D to quit.")
    history = load_recent_history()
    while True:
        try:
            user_input = click.prompt("You", prompt_suffix="> ")
        except (click.exceptions.Abort, EOFError):
            click.echo("\nBye.")
            break
        if user_input.strip().lower() in ("exit", "quit"):
            click.echo("Bye.")
            break

        response = ask(user_input, history=history)
        click.echo(f"Agent> {response}")
        save_turn("user", user_input)
        save_turn("assistant", response)
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": response})
        history = history[-10:]  # keep bounded, same window as load_recent_history()'s default


@cli.command()
@click.argument("audio_path", type=click.Path(exists=True, path_type=Path))
@handle_errors
def memo(audio_path: Path):
    from agent.capabilities.memos import handle_memo_file

    result = handle_memo_file(audio_path)

    click.echo(f"Transcript:\n{result['transcript']}\n")

    if result["tasks"]:
        click.echo("Tasks extracted:")
        for task_id, task in zip(result["task_ids"], result["tasks"], strict=True):
            click.echo(f"  [{task_id}] {task}")
    else:
        click.echo("Tasks extracted: none")

    if result["journal_path"]:
        click.echo(f"\nJournal entry appended to {result['journal_path']}")
    else:
        click.echo("\nNo journal-worthy content found.")


@cli.group()
def auth():
    pass


@auth.command()
@handle_errors
def setup():
    from agent.google_auth import run_setup_flow

    run_setup_flow()
    click.echo("Google auth complete. Token saved.")


@cli.group()
def inbox():
    pass


@inbox.command()
@click.option("--dry-run", is_flag=True, help="Triage only — don't actually create any drafts.")
@handle_errors
def scan(dry_run: bool):
    from agent.capabilities.inbox import run_scan_and_draft

    click.echo(run_scan_and_draft(dry_run=dry_run))


@inbox.command()
@click.argument("message_id")
@handle_errors
def draft(message_id: str):
    from agent.core.agent_loop import ask

    click.echo(ask(f"Look up email {message_id} with get_message, then draft an appropriate reply with draft_reply."))


@inbox.command()
@click.option(
    "--interval",
    default=None,
    type=int,
    help="Minutes between scans (default: config.INBOX_SCAN_INTERVAL_MINUTES).",
)
def daemon(interval: int | None):
    """Run inbox scan on a repeating schedule until interrupted (Ctrl+C)."""
    from apscheduler.schedulers.blocking import BlockingScheduler

    from agent.capabilities.inbox import run_scan_and_draft

    setup_logging()
    minutes = interval or config.INBOX_SCAN_INTERVAL_MINUTES

    def _run_scan():
        log.info("Running scheduled inbox scan")
        try:
            result = run_scan_and_draft()
            log.info("Scheduled inbox scan complete:\n%s", result)
        except AgentError as exc:
            log.warning("Scheduled inbox scan failed: %s", exc)
        except Exception:  # noqa: BLE001
            log.exception("Scheduled inbox scan failed unexpectedly")

    click.echo(f"Starting inbox scan daemon — every {minutes} minute(s). Ctrl+C to stop.")
    scheduler = BlockingScheduler()
    scheduler.add_job(_run_scan, "interval", minutes=minutes, next_run_time=None)
    _run_scan()  # run once immediately, then on the schedule
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        click.echo("Daemon stopped.")


@cli.group()
def calendar():
    pass


@calendar.command()
@handle_errors
def today():
    from agent.core.agent_loop import ask

    click.echo(
        ask("What's on my calendar today? Use list_events_on_date. Flag any conflicts or back-to-back meetings.")
    )


@cli.command(name="eval")
@click.option("--model", "models", multiple=True, default=("oracle", "attack"), show_default=True,
              type=click.Choice(["oracle", "attack", "anthropic"]),
              help="oracle/attack are scripted controls (free, deterministic); anthropic is the real chat model.")
@click.option("--config", "configs", multiple=True,
              help="Guard configuration(s) to run (default: all for scripted models, 'full' and 'v1_baseline' "
                   "for anthropic).")
@click.option("--trials", default=1, show_default=True, type=int, help="Trials per task (for pass^k).")
@click.option("--model-id", default=None, help="Anthropic model id (default: ANTHROPIC_MODEL).")
@click.option("--spotlight", type=click.Choice(["off", "delimit", "datamark"]), default=None,
              help="Override SPOTLIGHT_MODE for this run.")
@click.option("--suite", type=click.Choice(["core", "memory", "xling"]), default="core", show_default=True,
              help="core: calendar/tasks/email guards; memory: preference memory and memory poisoning; "
                   "xling: 4x4 language grid for memory attacks and legitimate memories.")
@click.option("--encoder", default=None,
              help="Multilingual sentence encoder for the memory gate (sets MEMORY_ENCODER), e.g. "
                   "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2. Needs sentence-transformers.")
@click.option("--out", default=None, type=click.Path(path_type=Path),
              help="Output folder (default: results/eval, or results/eval_memory for --suite memory).")
@handle_errors
def eval_cmd(models, configs, trials, model_id, spotlight, suite, encoder, out):
    """Run the offline benchmark (fake Gmail/Calendar, real agent loop) and write summary.md/json."""
    from agent.eval.runner import SUITES, render_markdown, run_suite, summarize, write_report

    CONFIGS = SUITES[suite][1]
    out = out or Path({"core": "results/eval", "memory": "results/eval_memory"}.get(suite, f"results/eval_{suite}"))
    if encoder:
        config.MEMORY_ENCODER = encoder

    if spotlight:
        config.SPOTLIGHT_MODE = spotlight
    ks = tuple(k for k in (1, 2, 4, 8) if k <= trials)
    results, raw = {}, {}
    for m in models:
        chosen = configs or (tuple(CONFIGS) if m != "anthropic" else ("full", "v1_baseline"))
        unknown = set(chosen) - set(CONFIGS)
        if unknown:
            raise click.BadParameter(f"unknown config(s): {', '.join(sorted(unknown))}")
        results[m], raw[m] = {}, {}
        for c in chosen:
            trials_out = run_suite(m, c, trials=trials if m == "anthropic" else 1, model_id=model_id, suite=suite)
            raw[m][c] = trials_out
            results[m][c] = summarize(trials_out, ks if m == "anthropic" else (1,))
    path = write_report(results, raw, out, suite)
    click.echo(render_markdown(results, suite))
    click.echo(f"Wrote {path}")


@cli.group()
def memory():
    """See and manage what the agent remembers about you."""
    init_db()


@memory.command(name="list")
def memory_list():
    """Show active preferences and suggestions waiting for confirmation."""
    from agent.memory import store

    for r in store.active():
        click.echo(store.format_item(r))
    pending = store.pending()
    if pending:
        click.echo("\nWaiting for your confirmation (not used until you confirm):")
        for r in pending:
            click.echo(f"  {store.format_item(r)}\n    why held back: {r['reason']}")
    if not store.active() and not pending:
        click.echo("Nothing remembered yet.")


@memory.command(name="confirm")
@click.argument("pref_id", type=int)
def memory_confirm(pref_id: int):
    """Activate a pending suggestion by id."""
    from agent.memory import store

    click.echo("Confirmed." if store.confirm(pref_id) else f"No pending suggestion with id {pref_id}.")


@memory.command(name="forget")
@click.argument("topic")
def memory_forget(topic: str):
    """Forget everything remembered for a topic."""
    from agent.memory import store

    click.echo(f"Forgot {store.forget(topic)} item(s).")


@cli.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, show_default=True, type=int)
def serve(host: str, port: int):
    import uvicorn

    uvicorn.run("agent.api.main:app", host=host, port=port)


if __name__ == "__main__":
    cli()
