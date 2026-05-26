---
type: risk-audit
date: 2026-05-21
owner: contreras
status: active_watch
decision: "approve Gutierrez Tier A controlled operation; narrow Ramirez to a read-only ESO/funding bottleneck diagnostic; keep rails unchanged because deposit is not visible"
evidence: "reviewed all-hands directive, Gutierrez watchdog reports, watchdog_status.json, watchdog loop log, live funding log, prior capital rails, and Ramirez fixed6050/signal-lab reports"
next_action: "Gutierrez continues Tier A watchdog/live monitoring; Ramirez must deliver one causal ESO/funding diagnostic by 2026-05-21T18:30Z or be classified as tempo failure"
---

# All-Hands Cycle Audit

## Decision

Gutierrez line: **approve / continue** under Tier A only.

Ramirez line: **narrow**. His last fixed6050 work is acceptable lab evidence for
paper/shadow only, but it is not the current bottleneck. The live bottleneck is
`SIGNUSDT` passing the funding/EMA layer while the full engine blocks via ESO
quiet-zone. Ramirez owes a targeted diagnostic, not a broad signal roadmap.

No escalation to the user is required now. No live threshold relaxation, symbol
expansion, leverage change, or manual/ad hoc order path is approved.

## Gutierrez Audit

Evidence accepted:

- Watchdog latest status: `2026-05-21T17:55:02Z`, decision `ok`.
- Account: equity `20.44 USDT`, available `20.42 USDT`.
- Deposit: user-reported `50` is still not visible; Tier A remains active.
- Runner: one funding log group,
  `data\logs\funding_live_20260521_101715.log`.
- Process tree: PID `25468`, child `15508`, same command/log group.
- Rails in log: `Posiciones: 1`, `Margen live: $6.00/$3.00`,
  leverage `10x`, `Monitor-only: NO`.
- Position state: `pos=0/1`; no open live exposure at the inspected tail.
- Signal state: raw `SIGNUSDT BUY OK`, but full engine rejects with
  `btc_vol_gate_quiet_zone`; BTC Hamiltonian rejects on weak/negative gates.

Classification: no fill is currently a **strategy-filter outcome**, not an
operational failure. The runner is live, account is visible, and the full engine
is enforcing the approved gate.

Weak evidence:

- Gutierrez's compact report says only "monitor" and omits explicit open-position
  count, latest log rejection class, and API-rate-limit impact.
- Live log shows Bybit rate-limit errors around `10:30` and `10:45`; the engine
  recovered and continued, so this is not a block yet.

Decision: continue Tier A. Gutierrez must not start a duplicate runner or change
rails. If the watchdog becomes non-`ok`, that specific blocker takes priority
over signal hunting.

## Ramirez Audit

Latest available Ramirez artifacts are from `2026-05-20`; no new
`2026-05-21` Ramirez report exists in the vault at this audit.

Accepted prior work:

- `fixed6050` evaluator is falsifiable, CPU-cheap, reproducible, and
  operator-useful for a future paper/shadow audit.
- It does not justify live capital or live threshold edits.

Current gap:

- The active bottleneck is not fixed6050. It is funding signal versus ESO
  quiet-zone gating in the live funding engine.
- Ramirez has not yet delivered a causal test for whether ESO quiet-zone should
  be kept, narrowed, parameterized, or paper-shadowed for funding entries.

Required next artifact:

- One read-only local diagnostic tied to current live logs/config.
- Compare funding candidates with and without ESO quiet-zone over recent Bybit
  H4 history or available cached/logged cycles.
- Report counts: candidate count, ESO-blocked count, post-gate pass count,
  hypothetical paper outcomes if measurable, and failure modes.
- State one decision: keep ESO as-is, narrow it, parameterize it for paper
  shadow, or kill the change.

Decision: narrow. If Ramirez does not produce this by `2026-05-21T18:30Z`,
classify as tempo failure and keep live operation unchanged.

## Rails

Rails remain unchanged.

- Active tier: Tier A.
- Max live positions: `1`.
- Margin caps: primary `6 USDT`, secondary `3 USDT`.
- Leverage: `10x` ceiling; no increase.
- Deposit sizing: blocked until exchange status shows verified equity at or
  above `60 USDT`.
- Allowed live path: existing controlled runner only.
- Allowed live symbols: current production funding universe plus `BTCUSDT`.
- Blocked: quantum alts live, ETF-flow live, fixed6050 live, manual orders,
  ad hoc order scripts, threshold relaxation, and new symbols.

No TP/SL verification block is active because there is no open position in the
inspected state. If a fill occurs, TP/SL must be confirmed immediately.

## Demands

Gutierrez must continue:

- watchdog/live runner monitoring every cycle;
- account equity and available balance checks;
- deposit visibility check;
- open-position count and TP/SL verification after any fill;
- signal classification: no signal, ESO gate block, API issue, risk rail, or
  code bug;
- immediate report on fill, reject, runner death, duplicate owner, or non-`ok`
  watchdog decision.

Ramirez must deliver:

- artifact path in `company-vault/agents/ramirez`;
- falsifiable ESO/funding claim;
- cheapest CPU/read-only diagnostic command or script path;
- operator handoff for Gutierrez that does not touch live capital;
- kill condition.

## Blocks

Immediate block conditions:

- account or open-position verification fails;
- live runner duplicates by independent log group;
- open exposure exists and TP/SL cannot be verified;
- watchdog decision becomes non-`ok`;
- API/rate-limit errors prevent account/position verification for a full
  monitoring cycle;
- any agent proposes ESO disablement, threshold relaxation, symbol expansion,
  leverage increase, or allocation increase without evidence and Contreras
  approval;
- deposit becomes visible and rails are not updated before sizing from it.

## Next Review

Next review is due at the first of:

- any fill, reject, TP/SL event, runner death, duplicate runner, or watchdog
  non-`ok`;
- deposit visibility change;
- Ramirez diagnostic delivery;
- `2026-05-21T18:30Z`.

Montoya can report: live operation is running but honestly filtered; research
is narrowed to the exact gate causing inactivity.
