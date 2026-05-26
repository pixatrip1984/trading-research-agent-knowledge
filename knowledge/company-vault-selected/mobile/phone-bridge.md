---
type: process
date: 2026-05-20
owner: montoya
status: active
decision: use Telegram as the first phone bridge to Montoya
evidence: local trading stack already uses Telegram notifications and company-vault can persist phone messages
next_action: set token/chat environment variables and start the bridge in tmux
---

# Montoya Phone Bridge

## Purpose

Let the user talk to Montoya from a phone without giving the bridge live trading
authority.

## Channel

Telegram bot polling.

## Setup

Export these environment variables in the shell that starts the bridge:

```bash
export MONTOYA_TELEGRAM_BOT_TOKEN="..."
export MONTOYA_TELEGRAM_CHAT_ID="..."
```

The bridge also accepts existing `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`
if the Montoya-specific variables are not set.

Start:

```bash
/home/dell/space/company-vault/tools/start_montoya_telegram.sh
```

Stop:

```bash
/home/dell/space/company-vault/tools/stop_montoya_telegram.sh
```

Check:

```bash
tmux ls
tail -n 50 /home/dell/space/company-vault/mobile/telegram_bridge.log
```

## Phone Commands

- `/brief` - latest Montoya report.
- `/status` - vault status and latest agent reports.
- `/queue` - open phone inbox.
- `/agent gutierrez` - latest Gutierrez report.
- `/agent ramirez` - latest Ramirez report.
- `/agent contreras` - latest Contreras report.
- `/ask <text>` - record a message for Montoya.
- `/montoya <text>` - record a message and run Codex only if
  `MONTOYA_ENABLE_CODEX_EXEC=1` is set.
- `/gutierrez <text>` - shortcut for "Montoya, direct Gutierrez".
- `/ramirez <text>` - shortcut for "Montoya, direct Ramirez".
- `/contreras <text>` - shortcut for "Montoya, direct Contreras".

The shortcuts do not bypass Montoya. They route the phone message through
Montoya so the executive layer stays between the user and the agents.

## Safety

Default mode does not run Codex, place trades, change capital, restart funding,
or use paid compute. It only writes phone messages into:

`/home/dell/space/company-vault/mobile/inbox/`

Codex execution from Telegram is opt-in:

```bash
export MONTOYA_ENABLE_CODEX_EXEC=1
```

For current-paper or current-web research from the phone, also enable web
search for Codex exec:

```bash
export MONTOYA_ENABLE_WEB_SEARCH=1
```

Do not enable it unless you accept that phone messages can start a Codex exec
cycle. Even then, Montoya's prompt blocks live capital, leverage changes,
secret exposure, and paid compute unless explicitly authorized.
