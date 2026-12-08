"""Spread of random-eviction results across random draws.

Usage:
    python analyze_seeds.py results/sweep_rand.jsonl results/seed*.jsonl [--extra results/sink_r0.1.jsonl ...]

Each file in the positional list holds one RandomPress draw (seed 0 is the original sweep). --extra files are
other draws to list alongside (e.g. the '+none' rows from the prefix-protection runs, which use our own eviction
implementation). For every eviction ratio, prints hop1 / hop2 / two-hop accuracy, J, CFR and New CF per draw, then
the mean, standard deviation and range over the RandomPress draws. New CF uses the full-cache run in --ref.
"""

import argparse
import collections
import json
import statistics

HOPS = ("hop1", "hop2", "two_hop")


def metrics(rows, base):
    n = len(rows)
    acc = [sum(r[h]["correct"] for r in rows.values()) / n for h in HOPS]
    both = [i for i, r in rows.items() if r["hop1"]["correct"] and r["hop2"]["correct"]]
    still = [i for i in both if i in base]
    fails = lambda ids: sum(not rows[i]["two_hop"]["correct"] for i in ids)
    cfr = fails(both) / len(both) if both else float("nan")
    new_cf = fails(still) / len(still) if still else float("nan")
    return {"n": n, "hop1": acc[0], "hop2": acc[1], "two_hop": acc[2], "J": len(both) / n, "CFR": cfr,
            "New CF": new_cf, "counts": f"{fails(both)}/{len(both)}, {fails(still)}/{len(still)}"}


def load(path):
    out = collections.defaultdict(dict)
    for line in open(path):
        row = json.loads(line)
        out[row["condition"]][row["id"]] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("draws", nargs="+")
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--ref", default="results/sweep_base.jsonl")
    args = parser.parse_args()

    ref = load(args.ref)["full"]
    base = {i for i, r in ref.items() if all(r[h]["correct"] for h in HOPS)}
    keys = ("hop1", "hop2", "two_hop", "J", "CFR", "New CF")

    draws = [(p, load(p)) for p in args.draws]
    extras = [(p, load(p)) for p in args.extra]
    ratios = sorted({c for _, g in draws for c in g if c.startswith("rand") and "+" not in c})
    for cond in ratios:
        print(f"\n{cond}")
        print(f"{'draw':<34} {'n':>4} " + " ".join(f"{k:>7}" for k in keys) + "  CFR k/n, New CF k/n")
        vals = []
        for path, g in draws:
            if cond not in g:
                continue
            m = metrics(g[cond], base)
            vals.append(m)
            print(f"{path:<34} {m['n']:>4} " + " ".join(f"{m[k]:>7.3f}" for k in keys) + f"  {m['counts']}")
        for path, g in extras:
            if f"{cond}+none" in g:
                m = metrics(g[f"{cond}+none"], base)
                print(f"{path + ' (+none)':<34} {m['n']:>4} " + " ".join(f"{m[k]:>7.3f}" for k in keys)
                      + f"  {m['counts']}")
        if len(vals) > 1:
            for label, fn in (("mean", statistics.mean), ("sd", statistics.stdev),
                              ("min", min), ("max", max)):
                print(f"{label:<34} {'':>4} " + " ".join(f"{fn([v[k] for v in vals]):>7.3f}" for k in keys))


if __name__ == "__main__":
    main()
