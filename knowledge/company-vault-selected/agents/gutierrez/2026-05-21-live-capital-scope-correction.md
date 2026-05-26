---
type: live-status
date: 2026-05-21
owner: gutierrez
status: active_no_full_signal
decision: distinguish user-visible Bybit capital from operable UNIFIED runner capital; keep Tier A controlled runner active
evidence: watchdog_status.json decision ok at 2026-05-21T21:41:20+00:00; account_equity 20.51, usdt_equity 20.44, available 20.42; funding runner 10496 -> 25668; FUND/SPOT read blocked by API permission 10005 per Montoya correction
next_action: monitor current controlled runner; Tier B activates only if operable UNIFIED equity reaches at least 60 USDT
---

# Live Capital Scope Correction

## Capital

- Minimum truth source: `/home/dell/space/company-vault/runtime/gutierrez/watchdog_status.json`
- Watchdog timestamp: `2026-05-21T21:41:20+00:00`
- Watchdog decision: `ok`
- UNIFIED account equity: `20.51 USDT`
- UNIFIED USDT equity used by runner: `20.44 USDT`
- Available to runner: `20.42 USDT`
- Tier: `Tier A`

Capital scope correction:

- Do not interpret this as total user-visible Bybit capital.
- `run_funding.py` reads the UNIFIED wallet only.
- Asset/FUND/SPOT coin-balance reads are blocked by Bybit API permission `10005`.
- If the user's deposit is in Funding/Spot, it may be visible to the user in Bybit UI but is not visible or usable by the current runner/API permission path.
- Tier B is not active because operable UNIFIED equity remains below `60 USDT`.

## Activity

- Controlled funding runner: active.
- Funding process tree: PID `10496`, child PID `25668`.
- Log group: `data\logs\funding_live_20260521_144023.log`
- Latest live log: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/funding_live_20260521_144023.log`
- Latest stdout log: `/mnt/c/Users/DELL/Desktop/PYTHON/bybit-limit-order/data/logs/gutierrez_funding_stdout_20260521_144023.log`
- Current live state from latest cycle: `pos=0/1`.

## Problem

No fill because there is no full-engine signal.

Latest candidate status:

- `SIGNUSDT` preliminary: `BUY OK`, funding `-0.000191`, threshold `0.000182`, ratio `1.05x`, EMA `+2.4%`.
- Full live engine gate: ESO BTC H4 volatility quiet-zone block.
- BTC Hamiltonian: no signal, `z=+0.032(low) al=1.071(OK) curv=14.940(OK) eff=0.002(low)`.

This is not a capital-size upgrade issue until the deposit is moved/visible in UNIFIED with current API permissions. It is not a runner absence issue; the runner is active.

## Decision

Action: keep the controlled Tier A runner active.

No duplicate live runner started. No manual/ad hoc order path used. No rails, leverage, thresholds, or symbols changed.

## Next Action

Continue watchdog monitoring. If the user wants the additional deposit to change posture, the practical requirement is to make the capital visible and usable in UNIFIED under the existing API-permission path; otherwise Tier A remains the correct operating tier.
