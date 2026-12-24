"""
Run dignn_pipeline.py N times as independent subprocesses (true "Restart &
Run All" each time — no shared state between runs) and report mean ± std
over the key metrics, for reporting in a paper.

Usage:
    python run_experiments.py            # 5 runs (default)
    python run_experiments.py --n 10     # custom number of runs
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE = os.path.join(SCRIPT_DIR, 'dignn_pipeline.py')
LOG_DIR = os.path.join(SCRIPT_DIR, 'outputs', 'logs')
CSV_PATH = os.path.join(SCRIPT_DIR, 'outputs', 'experiment_summary.csv')

METRICS = [
    'detection_threshold_C',
    'n_detected',
    'detection_rate',
    'avg_lead_time_h',
    'true_positive_total',
    'false_alerts_total',
    'false_alerts_per_turbine_month',
    'step7_accuracy',
    'step7_fault_accuracy',
    'step7_false_alert_accuracy',
]


def _fmt(v, spec):
    return format(v, spec) if v is not None else 'n/a'


def run_once(run_id, seed):
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f'{run_id}.log')
    env = os.environ.copy()
    env['DIGNN_RUN_ID'] = run_id
    env['DIGNN_SEED'] = str(seed)  # different seed per run -> std reflects real run-to-run variance
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, PIPELINE],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    elapsed = time.time() - t0
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(proc.stdout)

    if proc.returncode != 0:
        print(f'  [{run_id}] FAILED (exit code {proc.returncode}, {elapsed:.0f}s) - see {log_path}')
        return None

    result = None
    for line in proc.stdout.splitlines():
        if line.startswith('RESULT_JSON:'):
            result = json.loads(line[len('RESULT_JSON:'):])
    if result is None:
        print(f'  [{run_id}] completed but no RESULT_JSON found - see {log_path}')
        return None

    print(
        f"  [{run_id}] seed={seed} done in {elapsed/60:.1f} min | "
        f"detected={result['n_detected']}/{result['n_faults_total']} | "
        f"threshold={result['detection_threshold_C']:.2f}C | "
        f"false/turbine-month={result['false_alerts_per_turbine_month']:.2f} | "
        f"STEP7 acc={_fmt(result.get('step7_accuracy'), '.3f')} "
        f"(fault={_fmt(result.get('step7_fault_accuracy'), '.3f')})"
    )
    return result


def mean_std(results, key):
    vals = [r[key] for r in results if r.get(key) is not None]
    if not vals:
        return None, None
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=5, help='number of independent runs (default: 5)')
    parser.add_argument('--seed-base', type=int, default=42,
                        help='seed of run_01 (default: 42, same as a single run)')
    parser.add_argument('--seed-step', type=int, default=int(os.environ.get('DIGNN_ENSEMBLE', 4)),
                        help='run i uses seed_base + (i-1)*seed_step; default = ensemble size, so runs share no model')
    args = parser.parse_args()

    print(f'Running {PIPELINE} {args.n} times as independent processes...\n')
    results = []
    for i in range(1, args.n + 1):
        run_id = f'run_{i:02d}'
        seed = args.seed_base + (i - 1) * args.seed_step
        print(f'=== {run_id} ({i}/{args.n}) seed={seed} ===')
        r = run_once(run_id, seed)
        if r is not None:
            results.append(r)

    if not results:
        print('\nNo successful runs - nothing to summarize.')
        sys.exit(1)

    print('\n' + '=' * 72)
    print(f'SUMMARY over {len(results)}/{args.n} successful runs')
    print('=' * 72)
    for m in METRICS:
        mean, std = mean_std(results, m)
        if mean is None:
            continue
        print(f'  {m:35s}: {mean:.4f} +/- {std:.4f}')

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    fieldnames = list(results[0].keys())
    with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f'\nPer-run results saved to: {CSV_PATH}')
    print(f'Full logs per run saved to: {LOG_DIR}\\run_XX.log')


if __name__ == '__main__':
    main()
