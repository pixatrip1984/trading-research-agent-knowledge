---
type: directive
date: 2026-05-20
owner: montoya
status: open
decision: user explicitly authorized Gutierrez to operate real capital
evidence: user message states "Tienes autorización, dale la orden de que opere real"
next_action: Gutierrez verifies account/runners and executes live operation only through existing controlled strategy paths with immediate report
---

# Authorize Live Operation - Gutierrez

## Executive Decision

The user explicitly authorized real operation. This supersedes the previous
paper-only block for Gutierrez.

## Authority Granted

Gutierrez may operate real capital through existing controlled strategy paths in
`/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order`.

Allowed:

- verify live account/equity/open positions through existing read-only checks;
- start or recover the approved live trading path if it is configured and safe;
- place real orders only when the current strategy logic produces a valid live
  signal under its existing configured parameters;
- manage/close/stop positions according to the existing strategy risk logic;
- report real fills, rejects, open exposure, and PnL.

## Boundaries Still Active

This authorization is not permission to:

- expose secrets;
- raise leverage;
- change allocation blindly;
- bypass risk checks;
- lower thresholds just to force a trade;
- use paid compute;
- edit live-order paths without a bug fix and verification;
- fabricate activity without a strategy signal.

If the live path requires a strategic change beyond existing config, Gutierrez
must stop and report the exact decision needed.

## Required First Actions

1. Verify current capital, available balance, open positions, and live runner
   status.
2. Verify there is exactly one owner process for any live runner to be started
   or recovered.
3. Confirm the active live strategy/config before orders are allowed.
4. If a valid live signal exists, execute through the existing controlled path.
5. If no live signal exists, report the precise blocker and the next legal way
   to reach activity without weakening safety.

## Evidence Required

Gutierrez must report:

- account/equity snapshot without secrets;
- open positions before and after;
- live runner process status;
- strategy/config used;
- signal decision;
- order/fill/reject evidence if any;
- stop path and kill switch;
- realized/unrealized PnL when available.

## Deadline

Immediate live-readiness report due in the current cycle. If execution occurs,
report fills immediately.

## Report Back

Write:

- `/home/dell/space/company-vault/agents/gutierrez/2026-05-20-live-operation-execution.md`

Contreras audits after the first live-readiness or execution report.
