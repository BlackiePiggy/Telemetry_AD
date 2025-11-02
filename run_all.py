#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run full pipeline from step 1 for satellites m7, m8, m9, m12,
training LSTM, TCN, GRU models for 5 epochs each.
If any invocation fails, skip it and continue.
"""
import subprocess as sp
import sys, json, time
from pathlib import Path

SATELLITES = ["m8", "m9", "m12"]
MODELS = ["LSTM", "TCN", "GRU"]
EPOCHS = "5"

def run(cmd):
    print("\n" + "="*80)
    print("Running:", " ".join(cmd))
    print("="*80)
    start = time.time()
    try:
        # Run and stream output; do not raise on non‑zero return
        proc = sp.run(cmd)
        rc = proc.returncode
    except Exception as e:
        print(f"Exception while running: {e}")
        rc = 999
    took = time.time() - start
    print(f"-- finished with code {rc} in {took:.1f}s")
    return rc, took

def main():
    results = []
    py = sys.executable  # current python
    script = "main_pipeline.py"
    for sat in SATELLITES:
        for model in MODELS:
            cmd = [py, script, "--satellite", sat, "--model", model, "--epochs", EPOCHS, "--force"]
            rc, took = run(cmd)
            results.append({
                "satellite": sat,
                "model": model,
                "epochs": int(EPOCHS),
                "return_code": rc,
                "duration_sec": took,
                "status": "ok" if rc == 0 else "failed"
            })
    # Save a summary JSON
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "grid_run_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nSummary written to:", summary_path.resolve())

if __name__ == "__main__":
    sys.exit(main())
