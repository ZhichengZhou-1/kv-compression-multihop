"""Forward and backward accuracy, J and CFR per relation template and condition.

Usage:
    python analyze_templates.py results/pilot_*.jsonl

New CF uses the full-cache rows of the same template, when they are among the files.

Forward: hop1 (A -> B), hop2 (B -> C), two_hop (A -> C). Backward: b_hop1 (C -> B), b_hop2 (B -> A), b_two_hop
(C -> A). J is the fraction of items with both single-hop answers of that direction right; CFR is the fraction of
those whose two-hop answer is wrong. Counts are in parentheses.
"""

import argparse
import collections
import json

DIRECTIONS = {"fwd": ("hop1", "hop2", "two_hop"), "bwd": ("b_hop1", "b_hop2", "b_two_hop")}


def rate(fails, total):
    return f"{fails / total:.2f} ({fails}/{total})" if total else "--"


def summarize(rows, keys, base_ok):
    n = len(rows)
    acc = [sum(r[k]["correct"] for r in rows) / n for k in keys]
    both = [r for r in rows if r[keys[0]]["correct"] and r[keys[1]]["correct"]]
    fails = sum(not r[keys[2]]["correct"] for r in both)
    still = [r for r in both if r["id"] in base_ok]
    new_fails = sum(not r[keys[2]]["correct"] for r in still)
    return acc + [len(both) / n, rate(fails, len(both)), rate(new_fails, len(still)) if base_ok else "--"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    groups = collections.defaultdict(list)
    for path in args.files:
        for line in open(path):
            row = json.loads(line)
            groups[(row.get("template", "father_work"), row["condition"])].append(row)

    print(f"{'template':<17} {'condition':<18} {'n':>4} {'dir':<4} {'hop1':>5} {'hop2':>5} {'2-hop':>5} {'J':>5}  "
          f"{'CFR':<14} New CF")
    for (template, cond), rows in sorted(groups.items()):
        for direction, keys in DIRECTIONS.items():
            if keys[0] not in rows[0]:
                continue
            # New CF: items fully correct with this template's full cache (if it is among the files).
            full = groups.get((template, "full"), [])
            base_ok = {r["id"] for r in full if all(r[k]["correct"] for k in keys)} if cond != "full" else set()
            h1, h2, two, j, cfr, new_cf = summarize(rows, keys, base_ok)
            print(f"{template:<17} {cond:<18} {len(rows):>4} {direction:<4} {h1:>5.2f} {h2:>5.2f} {two:>5.2f} {j:>5.2f}  "
                  f"{cfr:<14} {new_cf}")


if __name__ == "__main__":
    main()
