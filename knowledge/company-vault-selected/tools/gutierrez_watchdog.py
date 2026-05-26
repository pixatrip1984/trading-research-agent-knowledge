#!/usr/bin/env python3
"""Read-only live watchdog and optional controlled recovery for Gutierrez.

The watchdog writes a structured status file and an agent-report note. It does
not print secrets. Optional recovery starts only the known funding runner using
the current Contreras rails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


VAULT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = VAULT / "runtime" / "gutierrez"
REPORT_DIR = VAULT / "agents" / "gutierrez"
REPO_WIN = r"C:\Users\DELL\Desktop\PYTHON\bybit-limit-order"
REPO_WSL = Path("/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order")
CONTROL_WIN = r"C:\Users\DELL\.codex\skills\gutierrez\scripts\gutierrez_control.py"


def now_utc() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def today_local() -> str:
    return dt.datetime.now().date().isoformat()


def windows_tool(*names: str) -> str | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def run(args: list[str], timeout: int = 45) -> dict:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as exc:
        return {"ok": False, "returncode": 127, "stdout": "", "stderr": str(exc)}
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": 124,
            "stdout": exc.stdout or "",
            "stderr": "timeout",
        }
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def ps_command(command: str, timeout: int = 45) -> dict:
    powershell = windows_tool("powershell", "powershell.exe", "pwsh", "pwsh.exe")
    if not powershell:
        return {"ok": False, "returncode": 127, "stdout": "", "stderr": "PowerShell unavailable"}
    return run([powershell, "-NoProfile", "-Command", command], timeout=timeout)


def process_rows() -> list[dict]:
    command = (
        "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
        "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"
    )
    result = ps_command(command, timeout=15)
    if not result["ok"] or not result["stdout"].strip():
        return []
    try:
        payload = json.loads(result["stdout"])
    except ValueError:
        return []
    rows = payload if isinstance(payload, list) else [payload]
    return [row for row in rows if isinstance(row, dict)]


def funding_processes(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        command = str(row.get("CommandLine") or "")
        lowered = command.lower().replace("\\", "/")
        if "run_funding.py" not in lowered or "--status" in lowered:
            continue
        out.append(
            {
                "pid": int(row.get("ProcessId") or 0),
                "parent_pid": int(row.get("ParentProcessId") or 0),
                "command": sanitize(command),
                "log_file": extract_log_file(command),
            }
        )
    return out


def paper_processes(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        command = str(row.get("CommandLine") or "")
        lowered = command.lower().replace("\\", "/")
        if "btc_sleeve_papertrade.py" not in lowered:
            continue
        out.append(
            {
                "pid": int(row.get("ProcessId") or 0),
                "parent_pid": int(row.get("ParentProcessId") or 0),
                "command": sanitize(command),
            }
        )
    return out


def sanitize(command: str) -> str:
    parts = []
    for part in command.split():
        lowered = part.lower()
        if "token" in lowered or "secret" in lowered or "api_key" in lowered:
            parts.append("[redacted]")
        elif len(part) > 180:
            parts.append(part[:177] + "...")
        else:
            parts.append(part)
    return " ".join(parts)


def extract_log_file(command: str) -> str | None:
    match = re.search(r"--log-file\s+([^\s]+)", command)
    return match.group(1) if match else None


def funding_status() -> dict:
    command = (
        f"Set-Location '{REPO_WIN}'; "
        r".\.venv\Scripts\python.exe run_funding.py --status"
    )
    result = ps_command(command, timeout=60)
    text = (result["stdout"] or "") + ("\n" + result["stderr"] if result["stderr"] else "")
    return {
        "ok": result["ok"],
        "returncode": result["returncode"],
        "equity": parse_float(r"equity=\$?([0-9]+(?:\.[0-9]+)?)", text)
        or parse_float(r"Balance:\s+\$([0-9]+(?:\.[0-9]+)?)", text),
        "available": parse_float(r"available=\$?([0-9]+(?:\.[0-9]+)?)", text),
        "candidate_lines": [line.strip() for line in text.splitlines() if ">>>" in line or "BTCUSDT" in line],
        "tail": text.splitlines()[-30:],
    }


def parse_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def latest_log(pattern: str) -> Path | None:
    log_dir = REPO_WSL / "data" / "logs"
    files = list(log_dir.glob(pattern))
    if not files:
        return None
    return max(files, key=lambda path: path.stat().st_mtime)


def tail(path: Path | None, lines: int = 40) -> list[str]:
    if path is None:
        return []
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def tier_for_equity(equity: float | None) -> dict:
    if equity is not None and equity >= 60.0:
        return {"name": "Tier B", "max_positions": 2, "primary_margin": 8.0, "secondary_margin": 4.0}
    return {"name": "Tier A", "max_positions": 1, "primary_margin": 6.0, "secondary_margin": 3.0}


def start_funding(tier: dict) -> dict:
    command = (
        f"Set-Location '{REPO_WIN}'; "
        r".\.venv\Scripts\python.exe "
        f"{CONTROL_WIN} start-funding "
        f"--max-positions {tier['max_positions']} "
        f"--primary-margin-usd {tier['primary_margin']} "
        f"--secondary-margin-usd {tier['secondary_margin']}"
    )
    result = ps_command(command, timeout=30)
    return {
        "attempted": True,
        "ok": result["ok"],
        "returncode": result["returncode"],
        "stdout_tail": result["stdout"].splitlines()[-20:],
        "stderr_tail": result["stderr"].splitlines()[-20:],
    }


def evaluate(args: argparse.Namespace) -> dict:
    status = funding_status() if not args.skip_status else {"ok": None, "equity": None, "available": None, "candidate_lines": [], "tail": []}
    rows = process_rows()
    funding = funding_processes(rows)
    paper = paper_processes(rows)
    log_groups = sorted({proc["log_file"] or f"pid:{proc['pid']}" for proc in funding})
    tier = tier_for_equity(status.get("equity"))
    latest_funding_log = latest_log("funding_live*.log")
    latest_stdout_log = latest_log("gutierrez_funding_stdout*.log")

    duplicate_live = len(log_groups) > 1
    live_running = bool(funding)
    recovery = {"attempted": False}
    decision = "ok"
    next_action = "monitor"

    if duplicate_live:
        decision = "breach_duplicate_live_runner"
        next_action = "manual_owner_cleanup_required"
    elif not live_running:
        decision = "breach_live_runner_absent"
        next_action = "start_controlled_runner" if args.auto_recover and status.get("ok") else "manual_recovery_required"
        if args.auto_recover and status.get("ok"):
            recovery = start_funding(tier)
            decision = "recovery_attempted" if recovery.get("attempted") else decision
            next_action = "verify_recovery_process_tree"
    elif status.get("ok") is False:
        decision = "status_api_failure"
        next_action = "verify_exchange_connectivity"

    return {
        "timestamp_utc": now_utc(),
        "decision": decision,
        "next_action": next_action,
        "status": status,
        "tier": tier,
        "processes": {"funding": funding, "btc_paper": paper, "funding_log_groups": log_groups},
        "logs": {
            "latest_funding_log": str(latest_funding_log) if latest_funding_log else None,
            "latest_stdout_log": str(latest_stdout_log) if latest_stdout_log else None,
            "funding_tail": tail(latest_funding_log, 50),
        },
        "recovery": recovery,
    }


def write_artifacts(payload: dict) -> tuple[Path, Path]:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    status_path = RUNTIME_DIR / "watchdog_status.json"
    report_path = REPORT_DIR / f"{today_local()}-gutierrez-live-watchdog-status.md"
    status_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    report_path.write_text(render_report(payload, status_path), encoding="utf-8")
    return status_path, report_path


def render_report(payload: dict, status_path: Path) -> str:
    status = payload["status"]
    tier = payload["tier"]
    funding = payload["processes"]["funding"]
    log_groups = payload["processes"]["funding_log_groups"]
    lines = [
        "---",
        "type: agent-report",
        f"date: {today_local()}",
        "owner: gutierrez",
        f"status: {payload['decision']}",
        f"decision: {payload['decision']}",
        f"evidence: {status_path}",
        f"next_action: {payload['next_action']}",
        "---",
        "",
        "# Gutierrez Live Watchdog Status",
        "",
        "## Capital",
        "",
        f"- Equity: {status.get('equity')}",
        f"- Available: {status.get('available')}",
        f"- Active rail: {tier['name']} positions={tier['max_positions']} margin={tier['primary_margin']}/{tier['secondary_margin']}",
        "",
        "## Runner",
        "",
        f"- Funding processes: {len(funding)}",
        f"- Funding log groups: {', '.join(log_groups) if log_groups else 'none'}",
        f"- Latest funding log: {payload['logs']['latest_funding_log']}",
        "",
        "## Signals",
        "",
    ]
    candidates = status.get("candidate_lines") or []
    if candidates:
        lines.extend(f"- {line}" for line in candidates[:8])
    else:
        lines.append("- none reported")
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- {payload['decision']}",
            f"- Next action: {payload['next_action']}",
            "",
            "## Recovery",
            "",
            f"- Attempted: {payload['recovery'].get('attempted')}",
            f"- OK: {payload['recovery'].get('ok')}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Gutierrez live watchdog")
    parser.add_argument("--auto-recover", action="store_true", help="restart the controlled funding runner if absent")
    parser.add_argument("--skip-status", action="store_true", help="skip read-only exchange status")
    args = parser.parse_args()
    payload = evaluate(args)
    status_path, report_path = write_artifacts(payload)
    print(json.dumps({"status": str(status_path), "report": str(report_path), "decision": payload["decision"]}, indent=2))
    return 2 if payload["decision"].startswith("breach") or payload["decision"].endswith("failure") else 0


if __name__ == "__main__":
    raise SystemExit(main())
