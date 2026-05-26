"""
extremes_parallel_master.py

Lanza en paralelo ramas de exploracion derivadas de `extremes_v1`
y consolida su salida textual junto con el benchmark actual.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


BASE = Path("/home/dell/space/quantum")
PYTHON = BASE.parent / ".venv" / "bin" / "python3"
SCRIPTS = [
    "extremes_branch_a.py",
    "extremes_branch_b.py",
]


def run_benchmark() -> str:
    code = r"""
import numpy as np, pandas as pd, sys, importlib.util
spec = importlib.util.spec_from_file_location('sigamp', '/home/dell/space/quantum/signal_amplification_research.py')
mod = importlib.util.module_from_spec(spec)
sys.modules['sigamp'] = mod
spec.loader.exec_module(mod)
df = pd.read_csv(mod.CSV_PATH, parse_dates=['timestamp']).sort_values('timestamp').reset_index(drop=True)
feat_df, feat_names = mod.build_features(df)
x_raw = feat_df[feat_names].values.astype(np.float64)
ts = pd.to_datetime(feat_df['timestamp'], utc=True)
prices = feat_df['close'].values
masks = {
    'val': ((ts > mod.VAL_END - pd.Timedelta(days=184)) & (ts <= mod.VAL_END)).values,
    'test': (ts > mod.VAL_END).values,
    'recent': (ts >= ts.max() - pd.Timedelta(days=14)).values,
}
probs = {}
for version in ['v3p','v3i','v3l']:
    model, ck = mod.load_checkpoint(version)
    x = mod.apply_scaler(x_raw, feat_names, ck)
    probs[version] = mod.model_probs(model, x)
base = 0.70 * probs['v3p'] + 0.24 * probs['v3i'] + 0.06 * probs['v3l']
bb = feat_df['bb_pos'].values
buy_thr = np.where(bb > 0.15, 0.66, 0.74)
sell_thr = np.where(bb < -0.15, 0.62, 0.64)
def sim(mask):
    idx = np.where(mask)[0]
    pred = base[idx].argmax(axis=1)
    conf = base[idx].max(axis=1)
    acts = []
    for i, p, c in zip(idx, pred, conf):
        if p == 2 and c >= buy_thr[i]:
            acts.append('BUY')
        elif p == 0 and c >= sell_thr[i]:
            acts.append('SELL')
        else:
            acts.append('HOLD')
    return mod.simulate(acts, prices[idx])
print('control_extremes_v1')
for split in ['val', 'test', 'recent']:
    res = sim(masks[split])
    print(f"  {split:6s} trades={res['n_trades']:3d} WR={res['win_rate']:5.1f}% PnL={res['pnl']:+6.2f} PF={res['profit_factor']:.2f}")
"""
    proc = subprocess.run(
        [str(PYTHON), "-c", code],
        cwd=BASE,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def main() -> int:
    print("=== Benchmark ===")
    print(run_benchmark())
    print()

    procs: list[tuple[str, subprocess.Popen]] = []
    for script in SCRIPTS:
        path = BASE / script
        if not path.exists():
            print(f"=== {script} ===")
            print("missing")
            print()
            continue
        proc = subprocess.Popen(
            [str(PYTHON), str(path)],
            cwd=BASE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        procs.append((script, proc))

    exit_code = 0
    for script, proc in procs:
        output, _ = proc.communicate()
        print(f"=== {script} ===")
        print(output.strip())
        print()
        if proc.returncode != 0:
            exit_code = proc.returncode

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
