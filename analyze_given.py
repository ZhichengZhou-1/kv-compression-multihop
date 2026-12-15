"""Summarize the B-given runs (eval_kv.py --given-bridge).

given_b asks the two-hop question with fact 1 stated in it, so only the second lookup comes from the cache.
For each condition (and eviction draw) this prints:
    hop1, hop2, 2hop, givenB  accuracy of each question
    J, CFR                    as in the report: both single-hop right, and P(two-hop wrong | J)
    CF: B fixes / still wrong composition failures (J and two-hop wrong) split by whether given_b is right.
                              "B fixes" means the failure was in finding B inside the two-hop question.
    gCFR                      P(given_b wrong | hop2 right): the second lookup fails when asked through A
                              with B given, although the direct question about B finds it.

Usage: python analyze_given.py results/given_*.jsonl
"""

import collections
import json
import sys


def frac(k, n):
    return f"{k / n:.2f} ({k}/{n})" if n else "--"


def main(paths):
    groups = collections.defaultdict(list)
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            groups[(r["condition"], r.get("eviction_seed", 0))].append(r)

    header = (f"{'condition':14s} {'draw':>4s} {'n':>4s}  hop1  hop2  2hop givenB     J  {'CFR':14s} "
              f"{'CF: B fixes':14s} {'still wrong':12s} {'gCFR':14s}")
    print(header)
    for (cond, seed), rows in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        n = len(rows)
        acc = {k: sum(r[k]["correct"] for r in rows) / n for k in ("hop1", "hop2", "two_hop", "given_b")}
        joint = [r for r in rows if r["hop1"]["correct"] and r["hop2"]["correct"]]
        cf = [r for r in joint if not r["two_hop"]["correct"]]
        fixed = sum(r["given_b"]["correct"] for r in cf)
        hop2_ok = [r for r in rows if r["hop2"]["correct"]]
        g_fail = sum(not r["given_b"]["correct"] for r in hop2_ok)
        print(f"{cond:14s} {seed:4d} {n:4d}  {acc['hop1']:.2f}  {acc['hop2']:.2f}  {acc['two_hop']:.2f}  "
              f"{acc['given_b']:.2f}  {len(joint) / n:.2f}  {frac(len(cf), len(joint)):14s} "
              f"{frac(fixed, len(cf)):14s} {len(cf) - fixed:<12d} {frac(g_fail, len(hop2_ok)):14s}")


if __name__ == "__main__":
    main(sys.argv[1:])
