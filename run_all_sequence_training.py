"""
Run all combinations of model and curve for train_sequence.py.

Models: transformer, 1dcnn, lstm, mamba
Curves: morton, hilbert, row_major

Total: 12 training runs.

Usage:
    .venv\\Scripts\\python.exe run_all_sequence_training.py
    .venv\\Scripts\\python.exe run_all_sequence_training.py --epochs 50
    .venv\\Scripts\\python.exe run_all_sequence_training.py --dry_run
    .venv\\Scripts\\python.exe run_all_sequence_training.py --fast_dev_run
"""

import subprocess
import sys
import time
import argparse

MODELS = ['transformer', '1dcnn', 'lstm', 'mamba']
CURVES = ['morton', 'hilbert', 'row_major']

PYTHON = sys.executable


def run_all(extra_args, dry_run=False):
    combos = [(m, c) for m in MODELS for c in CURVES]
    total = len(combos)
    results = []

    print("=" * 80)
    print(f"Sequence Training Sweep: {total} runs")
    print("=" * 80)
    for i, (model, curve) in enumerate(combos, 1):
        print(f"  [{i:2d}/{total}] {model:12s} + {curve}")
    print("=" * 80)
    if extra_args:
        print(f"Extra args passed to each run: {' '.join(extra_args)}")
    print()

    sweep_start = time.time()

    for i, (model, curve) in enumerate(combos, 1):
        cmd = [
            PYTHON, 'train_sequence.py',
            '--model', model,
            '--curve', curve,
        ] + extra_args

        header = f"[{i}/{total}] {model} + {curve}"
        print("\n" + "=" * 80)
        print(f"  STARTING: {header}")
        print(f"  Command:  {' '.join(cmd)}")
        print("=" * 80 + "\n")

        if dry_run:
            results.append((model, curve, 0, 'SKIPPED (dry run)'))
            continue

        run_start = time.time()
        ret = subprocess.run(cmd)
        elapsed = time.time() - run_start

        status = 'OK' if ret.returncode == 0 else f'FAILED (exit code {ret.returncode})'
        results.append((model, curve, elapsed, status))

        print(f"\n  FINISHED: {header} — {status} ({elapsed / 60:.1f} min)")

    sweep_elapsed = time.time() - sweep_start

    # Summary
    print("\n\n" + "=" * 80)
    print("SWEEP COMPLETE")
    print("=" * 80)
    print(f"{'Model':<14} {'Curve':<12} {'Time':>10}   Status")
    print("-" * 55)
    for model, curve, elapsed, status in results:
        t = f"{elapsed / 60:.1f} min" if elapsed > 0 else "—"
        print(f"{model:<14} {curve:<12} {t:>10}   {status}")
    print("-" * 55)
    print(f"Total wall time: {sweep_elapsed / 60:.1f} min")
    print("=" * 80)

    failed = [r for r in results if not r[3].startswith(('OK', 'SKIPPED'))]
    if failed:
        print(f"\n{len(failed)} run(s) failed.")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='Run all model x curve combinations for train_sequence.py',
    )
    parser.add_argument('--dry_run', action='store_true',
                        help='Print commands without running them')
    args, extra = parser.parse_known_args()

    run_all(extra, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
