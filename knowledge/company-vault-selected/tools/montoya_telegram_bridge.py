#!/usr/bin/env python3
"""Telegram bridge for Montoya and the company vault.

Default mode is safe: receive phone messages, write them to the vault, and
reply with vault-derived status. Live Codex execution is disabled unless
MONTOYA_ENABLE_CODEX_EXEC=1 is set explicitly.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MOBILE = ROOT / "mobile"
INBOX = MOBILE / "inbox"
STATE_PATH = MOBILE / "telegram_state.json"
LOG_PATH = MOBILE / "telegram_bridge.log"
MAX_TELEGRAM = 3900


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def today() -> str:
    return dt.date.today().isoformat()


def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")[:72] or "message"


def log(message: str) -> None:
    MOBILE.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(f"[{now_iso()}] {message}\n")


def load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return {"offset": 0}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"offset": 0}


def save_state(state: dict[str, Any]) -> None:
    MOBILE.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def env_value(primary: str, fallback: str | None = None) -> str:
    value = os.getenv(primary, "").strip()
    if value:
        return value
    if fallback:
        return os.getenv(fallback, "").strip()
    return ""


class Telegram:
    def __init__(self, token: str):
        self.base = f"https://api.telegram.org/bot{token}"

    def call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base}/{method}"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=payload.get("timeout", 35) + 10) as resp:
            body = resp.read().decode("utf-8")
        parsed = json.loads(body)
        if not parsed.get("ok"):
            raise RuntimeError(f"Telegram API error: {parsed}")
        return parsed

    def send(self, chat_id: str, text: str) -> None:
        chunks = split_message(text)
        for chunk in chunks:
            self.call("sendMessage", {"chat_id": chat_id, "text": chunk})

    def updates(self, offset: int, timeout: int) -> list[dict[str, Any]]:
        payload = {
            "offset": offset,
            "timeout": timeout,
            "allowed_updates": ["message"],
        }
        return self.call("getUpdates", payload).get("result", [])


def split_message(text: str) -> list[str]:
    if len(text) <= MAX_TELEGRAM:
        return [text]
    parts: list[str] = []
    while text:
        parts.append(text[:MAX_TELEGRAM])
        text = text[MAX_TELEGRAM:]
    return parts


def frontmatter(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    data: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return data
        if ":" in line and not line.startswith(" "):
            key, value = line.split(":", 1)
            data[key.strip()] = value.strip()
    return data


def latest_file(folder: Path) -> Path | None:
    files = sorted(folder.glob("*.md"))
    return files[-1] if files else None


def latest_report(agent: str) -> str:
    path = latest_file(ROOT / "agents" / agent)
    if not path:
        return f"No report found for {agent}."
    meta = frontmatter(path)
    body = path.read_text(encoding="utf-8", errors="replace")
    sections = extract_sections(body, ["Result", "Decision", "Next Action", "Risk"])
    out = [
        f"{agent.title()} latest",
        f"File: {path.relative_to(ROOT)}",
        f"Status: {meta.get('status', 'unknown')}",
        f"Decision: {meta.get('decision', 'unknown')}",
        f"Next: {meta.get('next_action', 'unknown')}",
    ]
    if sections:
        out.append("")
        out.append(sections)
    return "\n".join(out)[:MAX_TELEGRAM]


def extract_sections(markdown: str, names: list[str]) -> str:
    lines = markdown.splitlines()
    wanted = {f"## {name}" for name in names}
    chunks: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() in wanted:
            header = lines[i].strip()
            buf = [header]
            i += 1
            while i < len(lines) and not lines[i].startswith("## "):
                buf.append(lines[i])
                i += 1
            chunks.append("\n".join(buf).strip())
            continue
        i += 1
    return "\n\n".join(chunks)[:2600]


def vault_status() -> str:
    validator = ROOT / "tools" / "validate_vault.py"
    proc = subprocess.run(
        [sys.executable, str(validator), str(ROOT)],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    latest = []
    for agent in ("montoya", "gutierrez", "ramirez", "contreras"):
        path = latest_file(ROOT / "agents" / agent)
        if path:
            meta = frontmatter(path)
            latest.append(
                f"- {agent}: {path.name} | {meta.get('status', 'unknown')} | {meta.get('decision', 'unknown')}"
            )
        else:
            latest.append(f"- {agent}: no report")
    open_inbox = sorted(INBOX.glob("*.md"))
    return "\n".join(
        [
            "Montoya phone status",
            f"Vault: {proc.stdout.strip() or proc.stderr.strip()}",
            f"Inbox open: {len(open_inbox)}",
            "",
            "Latest reports:",
            *latest,
        ]
    )


def write_inbox_note(text: str, user_name: str, chat_id: str, message_id: Any) -> Path:
    INBOX.mkdir(parents=True, exist_ok=True)
    title = text.splitlines()[0].strip()[:80] or "phone message"
    stamp = dt.datetime.now().strftime("%Y-%m-%d-%H%M%S")
    path = INBOX / f"{stamp}-{slugify(title)}.md"
    safe_text = text.strip()
    content = f"""---
type: mobile-inbox
date: {today()}
owner: user
status: open
decision: pending
evidence: telegram chat {chat_id} message {message_id}
next_action: montoya_review
---

# Phone Message - {title}

## From

{user_name or "telegram-user"}

## Received

{now_iso()}

## Message

{safe_text}

## Montoya Handling

- Decision:
- Reply:
- Vault update:
"""
    path.write_text(content, encoding="utf-8")
    return path


def queue_summary() -> str:
    files = sorted(INBOX.glob("*.md"))
    if not files:
        return "Montoya inbox is empty."
    lines = ["Montoya inbox:"]
    for path in files[-10:]:
        meta = frontmatter(path)
        lines.append(f"- {path.name} | {meta.get('status', 'unknown')}")
    return "\n".join(lines)


def build_codex_prompt(text: str, target: str) -> str:
    if target == "gutierrez":
        target_line = (
            "The user's phone directive targets Gutierrez. Use $montoya and "
            "$gutierrez. Montoya remains the executive interface; Gutierrez "
            "owns any money-facing audit or paper-only work."
        )
    elif target == "ramirez":
        target_line = (
            "The user's phone directive targets Ramirez. Use $montoya and "
            "$ramirez. Montoya remains the executive interface; Ramirez owns "
            "research, papers, prototypes, and technical handoffs."
        )
    elif target == "contreras":
        target_line = (
            "The user's phone directive targets Contreras. Use $montoya and "
            "$contreras. Montoya remains the executive interface; Contreras "
            "owns risk, audit, tempo, gates, and kill decisions."
        )
    else:
        target_line = "Use $montoya as the executive interface."

    return f"""{target_line}

The user sent this phone message:
{text}

Respond in Spanish with a short Montoya brief suitable for Telegram. If the
message creates a decision or directive, update /home/dell/space/company-vault.
Route work through the proper agent and leave a vault artifact when the work
matters. Do not trade live, change capital, raise leverage, expose secrets,
restart funding, or start paid compute. Escalate instead when user authority is
required.
"""


def run_codex_montoya(text: str, target: str = "montoya") -> str:
    if os.getenv("MONTOYA_ENABLE_CODEX_EXEC", "").strip() != "1":
        return (
            "Recorded for Montoya. Live Codex execution from Telegram is disabled. "
            "Set MONTOYA_ENABLE_CODEX_EXEC=1 only when you want phone messages to run Codex."
        )

    prompt = build_codex_prompt(text, target)
    output = MOBILE / "last_codex_reply.txt"
    cmd = [
        "codex",
        "exec",
        "-C",
        "/home/dell/space",
        "--skip-git-repo-check",
        "--sandbox",
        "workspace-write",
        "--ask-for-approval",
        "never",
        "--output-last-message",
        str(output),
    ]
    if os.getenv("MONTOYA_ENABLE_WEB_SEARCH", "").strip() == "1":
        cmd.append("--search")
    cmd.append(prompt)
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=900, check=False)
    if output.exists():
        reply = output.read_text(encoding="utf-8", errors="replace").strip()
    else:
        reply = proc.stdout.strip() or proc.stderr.strip()
    if proc.returncode != 0:
        log(f"codex exec failed: rc={proc.returncode} stderr={proc.stderr[-1000:]}")
    return reply[:MAX_TELEGRAM] or "Codex returned no reply."


def handle_text(text: str, chat_id: str, user_name: str, message_id: Any) -> str:
    clean = text.strip()
    lower = clean.lower()
    if lower in {"/start", "/help"}:
        return (
            "Montoya phone bridge\n"
            "/brief - latest Montoya report\n"
            "/status - vault and latest agent reports\n"
            "/queue - open phone inbox\n"
            "/agent gutierrez|ramirez|contreras|montoya - latest report\n"
            "/ask <text> - record a message for Montoya\n"
            "/montoya <text> - record and optionally run Codex if enabled\n"
            "/gutierrez <text> - executive shortcut to Gutierrez\n"
            "/ramirez <text> - executive shortcut to Ramirez\n"
            "/contreras <text> - executive shortcut to Contreras"
        )
    if lower == "/brief":
        return latest_report("montoya")
    if lower == "/status":
        return vault_status()
    if lower == "/queue":
        return queue_summary()
    if lower.startswith("/agent "):
        agent = lower.split(maxsplit=1)[1].strip()
        if agent not in {"gutierrez", "ramirez", "contreras", "montoya"}:
            return "Unknown agent. Use gutierrez, ramirez, contreras, or montoya."
        return latest_report(agent)
    if lower.startswith("/ask "):
        msg = clean.split(maxsplit=1)[1]
        path = write_inbox_note(msg, user_name, chat_id, message_id)
        return f"Message recorded for Montoya: {path.relative_to(ROOT)}"
    if lower.startswith("/montoya "):
        msg = clean.split(maxsplit=1)[1]
        path = write_inbox_note(msg, user_name, chat_id, message_id)
        reply = run_codex_montoya(msg, "montoya")
        return f"Recorded: {path.relative_to(ROOT)}\n\n{reply}"
    for shortcut in ("gutierrez", "ramirez", "contreras"):
        prefix = f"/{shortcut} "
        if lower.startswith(prefix):
            msg = clean.split(maxsplit=1)[1]
            routed = f"Executive shortcut to {shortcut}: {msg}"
            path = write_inbox_note(routed, user_name, chat_id, message_id)
            reply = run_codex_montoya(msg, shortcut)
            return f"Recorded: {path.relative_to(ROOT)}\n\n{reply}"

    path = write_inbox_note(clean, user_name, chat_id, message_id)
    return f"Message recorded for Montoya: {path.relative_to(ROOT)}"


def bridge_loop(args: argparse.Namespace) -> int:
    token = env_value("MONTOYA_TELEGRAM_BOT_TOKEN", "TELEGRAM_BOT_TOKEN")
    allowed_chat = env_value("MONTOYA_TELEGRAM_CHAT_ID", "TELEGRAM_CHAT_ID")
    if not token:
        raise SystemExit("Missing MONTOYA_TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN")
    if not allowed_chat:
        raise SystemExit("Missing MONTOYA_TELEGRAM_CHAT_ID or TELEGRAM_CHAT_ID")

    tg = Telegram(token)
    state = load_state()
    offset = int(state.get("offset", 0))
    log("bridge started")
    if args.notify_start:
        tg.send(allowed_chat, "Montoya phone bridge online.")

    while True:
        try:
            updates = tg.updates(offset, args.timeout)
            for update in updates:
                offset = max(offset, int(update["update_id"]) + 1)
                state["offset"] = offset
                save_state(state)
                msg = update.get("message") or {}
                chat = msg.get("chat") or {}
                chat_id = str(chat.get("id", ""))
                if chat_id != str(allowed_chat):
                    log(f"rejected chat {chat_id}")
                    continue
                text = msg.get("text", "")
                if not text:
                    tg.send(chat_id, "Only text messages are supported for now.")
                    continue
                user = msg.get("from") or {}
                user_name = user.get("username") or user.get("first_name") or ""
                reply = handle_text(text, chat_id, user_name, msg.get("message_id"))
                tg.send(chat_id, reply)
                log(f"handled message {msg.get('message_id')}")
            if args.once:
                break
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            log(f"telegram error: {exc}")
            if args.once:
                raise
            time.sleep(args.sleep)
        except KeyboardInterrupt:
            log("bridge stopped by keyboard")
            break
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Poll once and exit")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--sleep", type=int, default=5)
    parser.add_argument("--notify-start", action="store_true")
    args = parser.parse_args()
    return bridge_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
