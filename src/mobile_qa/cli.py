"""CLI entrypoint for Autonomous Mobile QA."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from mobile_qa.agent.auditor import audit_run_dir
from mobile_qa.agent.llm import GeminiClient, OllamaClient, check_ollama_status
from mobile_qa.agent.runner import AgentRunner
from mobile_qa.android.device import AndroidDevice
from mobile_qa.config import Settings, find_adb_path
from mobile_qa.reporting.reporter import rebuild_report_from_dir

app = typer.Typer(
    name="mobile-qa",
    help="Autonomous Mobile QA: Agentic exploration and testing CLI for Android.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def doctor() -> None:
    """Check ADB, connected Android emulators/devices, and API key configuration."""
    settings = Settings()

    try:
        adb_path = find_adb_path(settings.adb_path)
        console.print(f"[green]OK[/green] ADB found: {adb_path}")
    except FileNotFoundError as exc:
        console.print(f"[red]FAIL[/red] {exc}")
        raise typer.Exit(code=1)

    devices = AndroidDevice.list_devices(adb_path)
    if not devices:
        console.print("[yellow]WARN[/yellow] No connected Android devices/emulators found.")
        console.print("      Start an emulator from Android Studio (Device Manager) and re-run.")
    else:
        table = Table(title="Connected Android Devices")
        table.add_column("Serial")
        table.add_column("State")
        table.add_column("Details")
        for dev in devices:
            table.add_row(dev["serial"], dev["state"], dev["details"])
        console.print(table)

    ollama_ok, ollama_models = check_ollama_status(settings.ollama_base_url)
    if ollama_ok:
        models_label = ", ".join(ollama_models) if ollama_models else "none"
        target_installed = any(
            m == settings.ollama_model or m == f"{settings.ollama_model}:latest"
            for m in ollama_models
        )
        status_tag = "[green]OK[/green]" if target_installed else "[yellow]WARN[/yellow]"
        console.print(
            f"{status_tag} Ollama reachable at {settings.ollama_base_url} "
            f"(models: {models_label})"
        )
        if not target_installed:
            console.print(
                f"      Target model [bold]{settings.ollama_model}[/bold] not installed yet. "
                f"Run: ollama pull {settings.ollama_model}"
            )
    else:
        console.print(
            f"[yellow]WARN[/yellow] Ollama server not reachable at {settings.ollama_base_url}"
        )

    if settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here":
        console.print(f"[green]OK[/green] GEMINI_API_KEY configured (model: {settings.gemini_model})")
    else:
        console.print(
            "[yellow]INFO[/yellow] GEMINI_API_KEY not set (only needed for --provider gemini)."
        )


@app.command()
def inspect(
    serial: Optional[str] = typer.Option(None, "--serial", "-s", help="Target device serial"),
    screenshot: Optional[Path] = typer.Option(
        None, "--screenshot", help="Optional path to save a screenshot"
    ),
) -> None:
    """Dump and print the simplified UI tree and screen hash of the active emulator screen."""
    device = AndroidDevice(serial=serial)
    device.connect()
    state = device.get_screen_state()

    console.print(state.to_prompt_text())
    console.print(f"\n[dim]Raw XML size: {state.raw_xml_length:,} chars[/dim]")

    if screenshot is not None:
        saved = device.screenshot(screenshot)
        console.print(f"[green]Screenshot saved:[/green] {saved}")


def _build_llm_client(
    provider: str,
    model: Optional[str],
    ollama_url: Optional[str],
    think: bool,
    settings: Settings,
    rate_limit: float,
    max_rpm: int,
    thinking_budget: int,
):
    if provider == "ollama":
        selected_model = model or settings.ollama_model
        resolved_url = ollama_url or settings.ollama_base_url
        return (
            OllamaClient(
                model=selected_model,
                base_url=resolved_url,
                think=think,
            ),
            selected_model,
        )
    api_key = settings.gemini_api_key
    if not api_key or api_key == "your_gemini_api_key_here":
        console.print(
            "[red]FAIL[/red] GEMINI_API_KEY is not configured. "
            "Copy [bold].env.example[/bold] to [bold].env[/bold] and set your Google AI Studio key."
        )
        raise typer.Exit(code=1)
    selected_model = model or settings.gemini_model
    return (
        GeminiClient(
            api_key=api_key,
            model=selected_model,
            min_interval_sec=rate_limit,
            thinking_budget=thinking_budget,
            max_rpm=max_rpm,
        ),
        selected_model,
    )


@app.command()
def run(
    package: str = typer.Argument(
        ..., help="Target Android package name (e.g. com.saucelabs.mydemoapp.android)"
    ),
    steps: int = typer.Option(25, "--steps", "-n", min=1, help="Maximum exploration steps"),
    serial: Optional[str] = typer.Option(None, "--serial", "-s", help="Target device serial"),
    provider: Optional[str] = typer.Option(
        None, "--provider", "-p", help="Explorer LLM provider: ollama or gemini"
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="Override default model name for the explorer provider"
    ),
    audit_provider: Optional[str] = typer.Option(
        None, "--audit-provider", help="Optional override provider for Stage 2 audit (ollama/gemini)"
    ),
    audit_model: Optional[str] = typer.Option(
        None, "--audit-model", help="Optional override model for Stage 2 audit"
    ),
    ollama_url: Optional[str] = typer.Option(
        None, "--ollama-url", help="Ollama server base URL"
    ),
    think: bool = typer.Option(
        True,
        "--think/--no-think",
        help="Default reasoning flag for Ollama",
    ),
    thinking_mode: str = typer.Option(
        "two_stage",
        "--thinking-mode",
        help="Mode: two_stage (fast explore + 1 deep post-run audit), fast, or deep",
    ),
    vision: bool = typer.Option(
        False, "--vision", help="Attach current screenshot to each LLM call"
    ),
    clear_data: bool = typer.Option(
        False, "--clear-data", help="Clear app data before launching"
    ),
    rate_limit: float = typer.Option(
        0.2, "--rate-limit", min=0.0, help="Minimum seconds between Gemini API calls"
    ),
    max_rpm: int = typer.Option(
        14, "--max-rpm", min=0, help="Max Gemini requests per minute (0 = unlimited)"
    ),
    step_delay: float = typer.Option(
        0.4, "--step-delay", min=0.0, help="Seconds to wait after executing each action"
    ),
    thinking_budget: int = typer.Option(
        0, "--thinking-budget", min=0, help="Gemini thinking token budget (0 = fastest)"
    ),
) -> None:
    """Run autonomous exploration and QA testing on an Android application."""
    settings = Settings()
    selected_provider = (provider or settings.llm_provider).lower()
    if selected_provider not in ("ollama", "gemini"):
        console.print(
            f"[red]FAIL[/red] Unknown provider '{selected_provider}'. Use 'ollama' or 'gemini'."
        )
        raise typer.Exit(code=1)

    selected_mode = thinking_mode.lower()
    if selected_mode not in ("two_stage", "fast", "deep"):
        console.print(
            f"[red]FAIL[/red] Unknown thinking-mode '{thinking_mode}'. Use 'two_stage', 'fast', or 'deep'."
        )
        raise typer.Exit(code=1)

    settings.rate_limit_delay_sec = rate_limit
    settings.max_rpm = max_rpm
    settings.step_delay_sec = step_delay

    llm_client, selected_model = _build_llm_client(
        provider=selected_provider,
        model=model,
        ollama_url=ollama_url,
        think=think,
        settings=settings,
        rate_limit=rate_limit,
        max_rpm=max_rpm,
        thinking_budget=thinking_budget,
    )

    audit_client = None
    audit_label = f"{selected_provider}/{selected_model}"
    if audit_provider or audit_model:
        a_provider = (audit_provider or selected_provider).lower()
        if a_provider not in ("ollama", "gemini"):
            console.print(
                f"[red]FAIL[/red] Unknown audit-provider '{a_provider}'. Use 'ollama' or 'gemini'."
            )
            raise typer.Exit(code=1)
        audit_client, a_model = _build_llm_client(
            provider=a_provider,
            model=audit_model,
            ollama_url=ollama_url,
            think=True,
            settings=settings,
            rate_limit=rate_limit,
            max_rpm=max_rpm,
            thinking_budget=max(thinking_budget, 512),
        )
        audit_label = f"{a_provider}/{a_model}"

    console.print(
        f"[cyan]Starting autonomous QA run[/cyan] on [bold]{package}[/bold] "
        f"(provider={selected_provider}, model={selected_model}, audit={audit_label}, "
        f"thinking_mode={selected_mode}, steps={steps}, step_delay={step_delay}s)"
    )

    device = AndroidDevice(serial=serial, adb_path=settings.adb_path)
    device.connect()

    runner = AgentRunner(
        device=device,
        llm_client=llm_client,
        audit_client=audit_client,
        package_name=package,
        settings=settings,
        max_steps=steps,
        use_vision=vision,
        clear_data=clear_data,
        console=console,
        thinking_mode=selected_mode,  # type: ignore[arg-type]
    )
    run_dir, metrics = runner.run()

    table = Table(title="Run Summary")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Package", metrics.package_name)
    table.add_row("Thinking Mode", metrics.thinking_mode)
    table.add_row("Duration (s)", str(metrics.duration_sec))
    table.add_row("Total Steps", str(metrics.total_steps))
    table.add_row("Unique Activities", str(metrics.unique_activities))
    table.add_row("Unique Screens", str(metrics.unique_screens))
    table.add_row("Unique Elements", str(metrics.unique_elements_interacted))
    table.add_row("Audit Completed", "Yes" if metrics.audit_completed else "No")
    table.add_row("Unique Crashes", str(metrics.unique_crashes))
    table.add_row("Total Crashes", str(metrics.total_crashes))
    table.add_row("Semantic Bugs", str(metrics.semantic_bugs_found))
    table.add_row("API Calls", str(metrics.api_calls))
    table.add_row("Tokens (in / out)", f"{metrics.total_input_tokens} / {metrics.total_output_tokens}")
    table.add_row("Session Log", str(run_dir / "session_log.json"))
    table.add_row("Report", str(run_dir / "report.md"))
    table.add_row("Output Dir", str(run_dir))
    console.print(table)


@app.command()
def audit(
    run_dir: Path = typer.Argument(..., help="Path to an existing run output directory"),
    provider: Optional[str] = typer.Option(
        None, "--provider", "-p", help="LLM provider for audit: ollama or gemini"
    ),
    model: Optional[str] = typer.Option(None, "--model", help="Override audit model name"),
    ollama_url: Optional[str] = typer.Option(None, "--ollama-url", help="Ollama server base URL"),
    think: bool = typer.Option(True, "--think/--no-think", help="Enable deep reasoning during audit"),
) -> None:
    """Run or re-run Stage 2 whole-session QA auditing on an existing run directory."""
    settings = Settings()
    selected_provider = (provider or settings.llm_provider).lower()
    if selected_provider not in ("ollama", "gemini"):
        console.print(
            f"[red]FAIL[/red] Unknown provider '{selected_provider}'. Use 'ollama' or 'gemini'."
        )
        raise typer.Exit(code=1)

    client, selected_model = _build_llm_client(
        provider=selected_provider,
        model=model,
        ollama_url=ollama_url,
        think=think,
        settings=settings,
        rate_limit=settings.rate_limit_delay_sec,
        max_rpm=settings.max_rpm,
        thinking_budget=512 if think else 0,
    )
    console.print(
        f"[cyan]Auditing[/cyan] {run_dir} with {selected_provider}/{selected_model} (think={think})..."
    )
    try:
        report_path, decision, sem_bugs = audit_run_dir(run_dir, client, think=think)
    except FileNotFoundError as exc:
        console.print(f"[red]FAIL[/red] {exc}")
        raise typer.Exit(code=1)

    console.print(
        f"[green]OK[/green] Audit complete: {len(sem_bugs)} semantic bug(s) found. "
        f"Report updated: {report_path}"
    )


@app.command()
def report(
    run_dir: Path = typer.Argument(..., help="Path to an existing run output directory"),
) -> None:
    """Regenerate report.md from JSON/JSONL artifacts inside a run directory."""
    try:
        report_path = rebuild_report_from_dir(run_dir)
    except FileNotFoundError as exc:
        console.print(f"[red]FAIL[/red] {exc}")
        raise typer.Exit(code=1)
    console.print(f"[green]OK[/green] Report generated: {report_path}")


if __name__ == "__main__":
    app()
