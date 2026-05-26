---
type: executive-decision
date: 2026-05-20
owner: montoya
status: implemented
decision: create a Telegram bridge for phone access to Montoya
evidence: user requested any way to communicate with Montoya from phone
next_action: start bridge after token and chat id are available
---

# Montoya Phone Bridge

## Decision

Use Telegram as the first mobile interface to Montoya.

## Scope

The bridge supports phone commands, vault status, latest agent reports, and
message capture into the vault inbox. It also supports executive shortcuts for
Gutierrez, Ramirez, and Contreras; the shortcuts route through Montoya and do
not bypass the executive layer.

## Safety

Default mode records messages and reads vault state only. Running Codex from a
Telegram message is disabled unless `MONTOYA_ENABLE_CODEX_EXEC=1` is explicitly
set. Web search for phone-triggered research is also explicit through
`MONTOYA_ENABLE_WEB_SEARCH=1`.
