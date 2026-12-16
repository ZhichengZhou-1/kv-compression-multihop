"""Build a paired bAbI v1.2 test sample from the Kaggle ZIP (standard library only)."""
import argparse
import collections
import hashlib
import json
import random
import statistics
import zipfile
from pathlib import Path

ZIP_SHA256 = "50e529ad9c7144a2b176802f7496f5878d53b4e95d93cb0de957517fa84b09b2"
TASKS = ["single-supporting-fact", "two-supporting-facts", "three-supporting-facts"]
SEED = 42
LOCATIONS = {"garden", "office", "bedroom", "kitchen", "bathroom", "hallway"}


def parse(data, task):
    stories = []
    for line_no, line in enumerate(data.decode('utf8').splitlines(), 1):
        if not line.strip():
            continue
        local_id, text = line.split(" ", 1)
        local_id = int(local_id)
        if local_id == 1:
            statements = {}
            stories.append([])
        if "\t" not in text:
            statements[local_id] = text.strip()
            continue
        q, gold, support = (s.strip() for s in text.split("\t"))
        support = [int(x) for x in support.split()]
        assert q.endswith("?") and gold in LOCATIONS
        assert len(support) == task and all(i in statements and i < local_id for i in support)
        ctx = "\n".join(statements.values())
        assert "?" not in ctx and "\t" not in ctx
        stories[-1].append(dict(id=task * 100000 + line_no, task=task, story=len(stories),
                               question_index=len(stories[-1]) + 1, line=line_no, context=ctx,
                               question=q, gold=gold, support=support, n_facts=len(statements)))
    assert len(stories) == 200 and all(len(s) == 5 for s in stories)
    return stories


def prepare(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != ZIP_SHA256:
        raise ValueError(f"Unexpected archive checksum: {digest}")
    items = []
    with zipfile.ZipFile(path) as archive:
        for task, name in enumerate(TASKS, 1):
            fn = f"tasks_1-20_v1-2/en/qa{task}_{name}_test.txt"
            stories = parse(archive.read(fn), task)
            # Sample distinct stories, assigning 20 per question position, independently per task.
            rng = random.Random(SEED + task)
            chosen = [s[i % 5] for i, s in enumerate(rng.sample(stories, 100))]
            assert len({x["story"] for x in chosen}) == 100
            assert set(collections.Counter(x["question_index"] for x in chosen).values()) == {20}
            sizes = [x["n_facts"] for x in chosen]
            print(fn, 'facts min/median/max:', min(sizes), statistics.median(sizes), max(sizes),
                  'gold:', dict(collections.Counter(x["gold"] for x in chosen)))
            items.append(chosen)
    rows = [r for triple in zip(*items) for r in triple]
    assert len(set(r["id"] for r in rows)) == 300
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("zip")
    p.add_argument("--out", default="items.jsonl")
    opts = p.parse_args()
    data = prepare(opts.zip)
    Path(opts.out).write_text("".join(json.dumps(r) + "\n" for r in data))
    print('items sha256:', hashlib.sha256(Path(opts.out).read_bytes()).hexdigest())
