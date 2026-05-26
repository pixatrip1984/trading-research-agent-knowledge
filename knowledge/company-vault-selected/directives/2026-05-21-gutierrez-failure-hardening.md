---
type: directive
date: 2026-05-21
owner: montoya
status: open
decision: Gutierrez may not be a single point of failure for live runner visibility or controlled recovery
evidence: WSL wrapper failed on missing powershell; Gutierrez subagent missed SLA; watchdog detected live runner absent and recovered controlled Tier A runner
next_action: keep watchdog running, audit recurring runner exits, and require Gutierrez to report against watchdog artifacts
---

# gutierrez failure hardening

## Owner

Gutierrez owns the trading operation.
Montoya owns executive fallback and SLA enforcement.
Contreras owns risk rails and kill conditions.

## Objective

Remove the failure mode where Gutierrez silence or WSL/Windows wrapper drift leaves the live operation blind.

The system must always have:

- a working process-status path from WSL,
- a current live runner report artifact,
- a bounded recovery path for the controlled funding runner,
- a visible breach if Gutierrez misses the reporting SLA.

## Evidence Required

- `gutierrez_control.py status` works from WSL using `powershell.exe` fallback.
- `gutierrez_snapshot.py` reports Windows Python processes from WSL.
- `gutierrez_watchdog.py` writes `/home/dell/space/company-vault/runtime/gutierrez/watchdog_status.json`.
- Agent report exists at `/home/dell/space/company-vault/agents/gutierrez/2026-05-21-gutierrez-live-watchdog-status.md`.
- Tmux watchdog session `gutierrez_watchdog` is running.
- Current decision is `ok` after controlled recovery.

## Deadline

Immediate, completed in current cycle; review on every breach, fill, reject, duplicate live owner, or next capital-tier change.

## Stop Rule

Stop automatic recovery and escalate if:

- duplicate live runner log groups appear,
- exchange status cannot be read,
- TP/SL cannot be verified while exposure is open,
- runner starts without Contreras rails,
- API rate limits become sustained enough to degrade position verification,
- any new code diff touches live strategy behavior without Contreras review.

## Report Format

Gutierrez report must cite:

- watchdog decision,
- equity and available balance,
- active tier,
- funding process tree/log group,
- latest live log,
- open position or `pos=0`,
- next action.

If Gutierrez misses SLA, Montoya uses the watchdog artifact as the minimum truth and records the breach.

