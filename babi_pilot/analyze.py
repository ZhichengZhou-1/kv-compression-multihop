"""Validate paired outputs, compute counts, and export items needing a scoring check."""
import argparse
import collections
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path
from score import score

CONDITIONS = ('full', 'rand0.25', 'kivi4', 'kivi2')
PLACES = {'bedroom', 'office', 'hallway', 'garden', 'kitchen', 'bathroom'}
LOCATION = re.compile(r'\b(?:' + '|'.join(sorted(PLACES)) + r')\b')


def location(row):
    # In a labelled answer, allow "Mary is in the garden." Without a label,
    # accept a bare final location only, never a sentence in the reasoning.
    if row['answer'] in PLACES:
        return row['answer']
    if row['marker'] and row['answer']:
        # Ignore lines of reasoning following a labelled answer. Task 3
        # sometimes repeats the query destination ("in X before the Y").
        line = row['answer'].splitlines()[0]
        before = re.search(r' before (?:the )?(\w+)\?$',row['question'].lower())
        head, _, clause = line.partition(' before ')
        if before and set(LOCATION.findall(clause)) == {before[1]} and LOCATION.search(head):
            line = head
        places = set(LOCATION.findall(line))
        if len(places) == 1:
            return next(iter(places))
    return ''


def paired_interval(grp, base):
    """Percentile CI for delta using the exact stratified bootstrap distribution.

    Resample a story with its two scores together. Preserve the five question
    positions. Each resampled difference takes only -1, 0 or 1, so convolution
    can integrate over all resamples without Monte Carlo error.
    """
    strata = collections.defaultdict(list)
    for i,r in grp.items():
        strata[r['question_index']].append(int(r['correct']) - int(base[i]['correct']))
    probs = {0: 1.0}
    for diffs in strata.values():
        freq = collections.Counter(diffs)
        for _ in diffs:
            new = collections.defaultdict(float)
            for total,p in probs.items():
                for diff,count in freq.items():
                    new[total+diff] += p * count / len(diffs)
            probs = new
    assert abs(sum(probs.values()) - 1) < 1e-9
    def quantile(q):
        cdf = 0.
        for k,p in sorted(probs.items()):
            cdf += p
            if cdf >= q:
                return round(100*k/len(grp), 2)
    return quantile(.025), quantile(.975)


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def analyze(file, dest, partial=False):
    meta = json.loads(Path(str(file) + '.meta.json').read_text())
    for field, name in [('data', 'items.jsonl'), ('scoring', 'score.py'), ('code', 'evaluate.py')]:
        assert meta[field] == hashlib.sha256(Path(name).read_bytes()).hexdigest(), name
    items = {r['id']: r for r in load('items.jsonl')}
    for t in (1, 2, 3):
        selected = [r for r in items.values() if r['task'] == t]
        assert len(selected) == len(set(r['story'] for r in selected)) == 100
        assert collections.Counter(r['question_index'] for r in selected) == {i:20 for i in range(1,6)}
    rows = load(file)
    grouped = collections.defaultdict(dict)
    for r in rows:
        it = items[r['id']]
        assert all(it[k] == r[k] for k in ('story','line','task','question','gold','question_index'))
        assert all(r[k] == v for k,v in score(r['pred'],r['gold']).items())
        r['location'] = location(r)
        r['correct'] = r['location'] == r['gold']
        assert r['report'] >= r['correct'] >= r['exact']
        assert (r['n_generated'] == meta['limit']) == r['truncated']
        cond = r['condition']
        assert cond in CONDITIONS
        ratio = 0.75 if cond == 'rand0.25' else 1.
        assert r['retained_tokens'] == int(r['n_ctx_tokens'] * ratio)
        g = grouped[r['task'], cond]
        assert r['id'] not in g
        g[r['id']] = r
    if not partial:
        assert len(rows) == len(items) * len(CONDITIONS) == 1200
    results, paired = [], []
    for task in (1, 2, 3):
        base = grouped[task,'full']
        for cond in CONDITIONS:
            grp = grouped[task,cond]
            if not grp:
                continue
            assert grp.keys() <= base.keys()
            parts = list(grp.values())
            total = len(parts)
            def count(key):
                return sum(r[key] for r in parts)
            ctx = [r['n_ctx_tokens'] for r in parts]
            flips = collections.Counter()
            for i, r in grp.items():
                b = base[i]
                assert r['n_ctx_tokens'] == b['n_ctx_tokens']
                label = ('wrong_both','gain','loss','right_both')[2*int(b['correct'])+int(r['correct'])]
                flips[label] += 1
                if cond != 'full':
                    paired.append(dict(task=task, condition=cond, id=i, outcome=label,
                                       gold=r['gold'], full_location=b['location'], location=r['location'],
                                       full_answer=b['answer'], answer=r['answer'],
                                       full_truncated=b['truncated'], truncated=r['truncated']))
            delta = flips['gain'] - flips['loss']
            lo, hi = paired_interval(grp, base) if cond!='full' and not partial else ('','')
            assert delta == count('correct') - sum(base[i]['correct'] for i in grp)
            stats = dict(task=task, condition=cond, n=total, correct=count('correct'),
                         accuracy_pct=round(100*count('correct')/total,2), delta_pp=round(100*delta/total,2),
                         delta_lo95_pp=lo, delta_hi95_pp=hi,
                         lost=flips['loss'], gained=flips['gain'], both_correct=flips['right_both'],
                         both_wrong=flips['wrong_both'], exact=count('exact'), substring=count('report'),
                         truncated=count('truncated'), no_marker=total-count('marker'),
                         invalid_location=sum(not r['location'] for r in parts),
                         substring_only_no_marker=sum(r['report'] and not r['correct'] and not r['marker'] for r in parts),
                         min_ctx=min(ctx), median_ctx=statistics.median(ctx), max_ctx=max(ctx),
                         median_generated=statistics.median(r['n_generated'] for r in parts))
            results.append(stats)
            print(f"T{task} {cond:9s} {stats['correct']:3}/{total}   lost {flips['loss']:2} gained {flips['gain']:2}   "
                  f"substr {stats['substring']:3}  cut {stats['truncated']:2}  no marker {stats['no_marker']:2}"
                  f"  invalid {stats['invalid_location']:2}  median ctx {stats['median_ctx']}")
    if not partial:
        dest = Path(dest)
        dest.mkdir(parents=True,exist_ok=True)
        write_csv(dest/'results.csv',results)
        write_csv(dest/'paired.csv',paired)
        write_csv(dest/'scored.csv', [{k:r[k] for k in ('task','condition','id','question','gold',
            'location','correct','exact','report','truncated','marker','n_ctx_tokens','n_generated')} for r in rows])
        check = [r for r in rows if r['report']!=r['exact'] or r['answer'] not in PLACES or r['truncated']]
        with (dest/'scoring_review.jsonl').open('w') as f:
            for row in check:
                f.write(json.dumps(row)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--partial', action='store_true')
    p.add_argument('--file', default='answers.jsonl')
    p.add_argument('--dest', default='.')
    opts = p.parse_args()
    analyze(opts.file, opts.dest, opts.partial)
