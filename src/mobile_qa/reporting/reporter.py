"""Generates human-readable Markdown QA reports from test run artifacts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from mobile_qa.models import (
    BugReport,
    RunMetrics,
    ScreenCharter,
    SemanticBug,
    SessionAuditDecision,
    SessionLog,
    StepRecord,
)


def _rel_path(run_dir: Path, raw_path: str | None) -> str | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    try:
        return p.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def generate_markdown_report(
    run_dir: Path,
    metrics: RunMetrics,
    charters: list[ScreenCharter] | None = None,
    crash_reports: list[BugReport] | None = None,
    semantic_bugs: list[SemanticBug] | None = None,
    steps: list[StepRecord] | None = None,
    session_log: SessionLog | None = None,
    audit_decision: SessionAuditDecision | None = None,
) -> Path:
    """Write a structured Markdown QA report to `run_dir / 'report.md'`."""
    charters = charters or []
    crash_reports = crash_reports or []
    semantic_bugs = semantic_bugs or []
    steps = steps or []

    lines: list[str] = [
        f"# Autonomous Mobile QA Report — `{metrics.package_name}`",
        "",
        "## 1. Koşu Özeti",
        "",
        "| Metrik | Değer |",
        "| :--- | :--- |",
        f"| Paket | `{metrics.package_name}` |",
        f"| Araç / Mod | `{metrics.tool}` / `{metrics.thinking_mode}` |",
        f"| Süre (sn) | `{metrics.duration_sec}` |",
        f"| Toplam Adım | `{metrics.total_steps}` |",
        f"| Benzersiz Activity | `{metrics.unique_activities}` |",
        f"| Benzersiz Ekran (`screen_hash`) | `{metrics.unique_screens}` |",
        f"| Etkileşime Girilen Eleman | `{metrics.unique_elements_interacted}` |",
        f"| Bütüncül Analiz (Audit) | `{'Tamamlandı' if metrics.audit_completed else 'Yapılmadı'}` |",
        f"| Benzersiz / Toplam Crash | `{metrics.unique_crashes}` / `{metrics.total_crashes}` |",
        f"| Semantik / Yerleşim Hatası | `{metrics.semantic_bugs_found}` |",
        f"| API / LLM Çağrısı | `{metrics.api_calls}` |",
        f"| Token (Giriş / Çıkış) | `{metrics.total_input_tokens}` / `{metrics.total_output_tokens}` |",
        "",
    ]

    # Section 2: Audit Summary & Flows Tested
    lines.extend(["## 2. Uygulama Özeti ve Test Edilen Akışlar", ""])
    if audit_decision is not None and (audit_decision.app_summary or audit_decision.flows_tested):
        if audit_decision.app_summary:
            lines.append(audit_decision.app_summary)
            lines.append("")
        if audit_decision.flows_tested:
            lines.append("**Test Edilen Akışlar:**")
            for flow in audit_decision.flows_tested:
                lines.append(f"- {flow}")
            lines.append("")
    elif charters:
        for ch in charters:
            lines.append(f"### `{ch.screen_hash}` — {ch.screen_purpose}")
            for goal in ch.test_goals:
                lines.append(f"- [ ] {goal}")
            lines.append("")
    else:
        lines.append("_Koşu sonu bütüncül özet bulunamadı._")
        lines.append("")

    # Section 3: Screen Catalog
    lines.extend(["## 3. Keşfedilen Ekran Kataloğu", ""])
    if session_log is not None and session_log.screens:
        for shash, snap in session_log.screens.items():
            rel_shot = _rel_path(run_dir, snap.screenshot_path)
            shot_note = f" — [{rel_shot}]({rel_shot})" if rel_shot else ""
            lines.append(
                f"- **`{shash}`** (`{snap.activity_name or 'unknown'}`) "
                f"— {len(snap.elements_summary)} etkileşimli eleman{shot_note}"
            )
        lines.append("")
    else:
        lines.append("_Ekran kataloğu kaydı bulunamadı._")
        lines.append("")

    # Section 4: Crash / ANR Reports
    lines.extend(["## 4. Crash / ANR Hataları", ""])
    if not crash_reports:
        lines.append("_Bu koşuda crash, ANR veya süreç kapanması tespit edilmedi._")
        lines.append("")
    else:
        for report in crash_reports:
            lines.append(f"### {report.bug_id}: {report.crash.kind} — {report.crash.summary}")
            lines.append(f"- **İmza:** `{report.signature}`")
            rel_shot = _rel_path(run_dir, report.screenshot_path)
            if rel_shot:
                lines.append(f"- **Ekran Görüntüsü:** [{rel_shot}]({rel_shot})")
            if report.reproduction_steps:
                lines.append("- **Tekrar Üretme Adımları:**")
                for idx, step_text in enumerate(report.reproduction_steps, start=1):
                    lines.append(f"  {idx}. {step_text}")
            if report.crash.stack_trace:
                snippet = "\n".join(report.crash.stack_trace.splitlines()[:15])
                lines.extend(["", "```text", snippet, "```"])
            lines.append("")

    # Section 5: Whole-Session Semantic / Layout Anomalies
    lines.extend(["## 5. Bütüncül Oturum Analizi — Semantik / Yerleşim Hataları", ""])
    if not semantic_bugs:
        lines.append("_Bu koşuda crash-dışı semantik/yerleşim hatası tespit edilmedi._")
        lines.append("")
    else:
        for bug in semantic_bugs:
            lines.append(f"### {bug.bug_id} [{bug.severity.upper()}] — {bug.title}")
            lines.append(f"- **Kategori:** `{bug.category}` | **Adım:** `{bug.step_index}`")
            lines.append(f"- **Beklenen:** {bug.expected}")
            lines.append(f"- **Gerçekleşen:** {bug.actual}")
            if bug.evidence:
                lines.append(f"- **Gerekçe:** {bug.evidence}")
            rel_shot = _rel_path(run_dir, bug.screenshot_path)
            if rel_shot:
                lines.append(f"- **Ekran Görüntüsü:** [{rel_shot}]({rel_shot})")
            if bug.reproduction_steps:
                lines.append("- **Tekrar Üretme Adımları:**")
                for idx, step_text in enumerate(report_steps := bug.reproduction_steps, start=1):
                    lines.append(f"  {idx}. {step_text}")
            lines.append("")

    # Section 6: Category Breakdown & Step Trace
    lines.extend(["## 6. Test Kategorisi Dağılımı", ""])
    if steps:
        counts = Counter(step.action.test_category for step in steps)
        lines.append("| Kategori | Adım Sayısı |")
        lines.append("| :--- | :--- |")
        for cat, count in sorted(counts.items()):
            lines.append(f"| `{cat}` | {count} |")
        lines.append("")
    else:
        lines.append("_Adım kaydı bulunamadı._")
        lines.append("")

    lines.extend(["## 7. Adım İzi Özeti", ""])
    if not steps:
        lines.append("_Adım kaydı bulunamadı._")
    else:
        lines.append("| # | Kategori | Aksiyon | Fark / Değişim | Not |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for s in steps:
            act_label = s.target_element or s.action.action
            if s.action.text is not None:
                act_label = f'{act_label} ("{s.action.text[:25]}")'
            elif s.action.direction:
                act_label = f"{s.action.action} {s.action.direction}"
            outcome = (s.outcome_note or ("changed" if s.ui_changed else "same")).replace("|", "/")[:80]
            flags: list[str] = []
            if s.crashes:
                flags.append(f"CRASH({len(s.crashes)})")
            if s.semantic_bugs:
                flags.append(f"BUG({len(s.semantic_bugs)})")
            flag_str = " ".join(flags) or "-"
            lines.append(
                f"| {s.step_index} | `{s.action.test_category}` | {act_label.replace('|', '/')} | "
                f"{outcome} | {flag_str} |"
            )

    lines.append("")
    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def rebuild_report_from_dir(run_dir: Path) -> Path:
    """Regenerate `report.md` from JSON/JSONL artifacts inside an existing run directory."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"metrics.json not found in {run_dir}")
    metrics = RunMetrics.model_validate_json(metrics_path.read_text(encoding="utf-8"))

    steps: list[StepRecord] = []
    trace_path = run_dir / "trace.jsonl"
    if trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                steps.append(StepRecord.model_validate_json(line))

    charters: list[ScreenCharter] = []
    charters_path = run_dir / "charters.json"
    if charters_path.is_file():
        raw_charters = json.loads(charters_path.read_text(encoding="utf-8"))
        charters = [ScreenCharter.model_validate(item) for item in raw_charters]

    session_log: SessionLog | None = None
    session_path = run_dir / "session_log.json"
    if session_path.is_file():
        session_log = SessionLog.model_validate_json(session_path.read_text(encoding="utf-8"))

    audit_decision: SessionAuditDecision | None = None
    audit_path = run_dir / "audit.json"
    if audit_path.is_file():
        audit_decision = SessionAuditDecision.model_validate_json(
            audit_path.read_text(encoding="utf-8")
        )

    crash_reports: list[BugReport] = []
    semantic_bugs: list[SemanticBug] = []
    bugs_path = run_dir / "bugs.json"
    if bugs_path.is_file():
        raw_bugs = json.loads(bugs_path.read_text(encoding="utf-8"))
        crash_reports = [BugReport.model_validate(item) for item in raw_bugs.get("crashes", [])]
        semantic_bugs = [
            SemanticBug.model_validate(item) for item in raw_bugs.get("semantic_bugs", [])
        ]

    return generate_markdown_report(
        run_dir=run_dir,
        metrics=metrics,
        charters=charters,
        crash_reports=crash_reports,
        semantic_bugs=semantic_bugs,
        steps=steps,
        session_log=session_log,
        audit_decision=audit_decision,
    )
