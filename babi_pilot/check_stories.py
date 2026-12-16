"""Check sampled labels by replaying the unnumbered context; no support IDs or model outputs."""
import collections
import json


def solve(row):
    people, held = {}, {}
    history = collections.defaultdict(list)

    def move(obj, dest):
        if dest and (not history[obj] or history[obj][-1] != dest):
            history[obj].append(dest)

    for sentence in row['context'].splitlines():
        words = sentence.rstrip('.').replace(' there', '').split()
        person, action, what = words[0], words[1], words[-1]
        if action in ('moved', 'went', 'journeyed', 'travelled'):
            people[person] = what
            for obj, holder in held.items():
                if person == holder:
                    move(obj, what)
        elif action in ('picked', 'got', 'took', 'grabbed'):
            held[what] = person
            move(what, people.get(person))
        else:
            assert action in ('dropped', 'left', 'put', 'discarded')
            assert held.pop(what) == person

    words = row['question'].rstrip('?').split()
    if words[1] == 'is' and words[2] != 'the':
        return people[words[-1]]
    locations = history[words[3]]
    if words[1] == 'is':
        return locations[-1]
    assert words[1] == 'was' and words[4] == 'before'
    for i in range(len(locations) - 1, 0, -1):
        if locations[i] == words[-1]:
            return locations[i - 1]
    raise ValueError(row['id'])


if __name__ == '__main__':
    with open("items.jsonl") as f:
        rows = [json.loads(s) for s in f]
    assert len(rows) == 300
    for r in rows:
        answer = solve(r)
        assert answer == r['gold'], (r['id'], answer, r['gold'])
    print("All 300 labels match the replayed story states.")
