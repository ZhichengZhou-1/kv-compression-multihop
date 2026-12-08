"""Show progress and estimated finish time of the result files written by jobs.sh.

Usage (from the repo root):  python3 progress.py
"""
import datetime
import json
import os
import subprocess

# Output file -> rows expected when its job is done (items x conditions).
JOBS = {
    "relations_evict_7b_cot.jsonl": 960,
    "relations_kivi_7b_cot.jsonl": 960,
    "restore_kivi2_320a_7b_cot.jsonl": 1280,
    "restore_kivi2_320b_7b_cot.jsonl": 1280,
    "kivi4k_320_7b_cot.jsonl": 320,
    "pilot_qwen3_8b_cot.jsonl": 128,
    "sweep_qwen3_8b_cot_a.jsonl": 1600,
    "sweep_qwen3_8b_cot_b.jsonl": 1280,
    "sweep_qwen3_8b_cot_1.jsonl": 640,
    "sweep_qwen3_8b_cot_2.jsonl": 640,
    "sweep_qwen3_8b_cot_3.jsonl": 640,
    "sweep_qwen3_8b_cot_4.jsonl": 960,
}

now = datetime.datetime.now()
print(f"{'file':34s} {'rows':>11s} {'s/row':>6s} {'left':>7s}  finish")
for name, total in JOBS.items():
    path = os.path.join("results", name)
    if not os.path.exists(path):
        continue
    rows = [json.loads(line) for line in open(path)]
    recent = [r["seconds"] for r in rows[-40:]]
    per_row = sum(recent) / len(recent) if recent else 0.0
    left_h = (total - len(rows)) * per_row / 3600
    if len(rows) >= total:
        status = "done"
    else:
        age_min = (now.timestamp() - os.path.getmtime(path)) / 60
        finish = (now + datetime.timedelta(hours=left_h)).strftime("%a %H:%M")
        status = f"~{finish}" + (f"  (no new rows for {age_min:.0f} min)" if age_min > 15 else "")
    print(f"{name:34s} {len(rows):5d}/{total:<5d} {per_row:6.1f} {left_h:5.1f} h  {status}")

print()
try:
    subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-o", "%.10i %.2t %.10M %R"])
except FileNotFoundError:
    print("(squeue not available here)")
