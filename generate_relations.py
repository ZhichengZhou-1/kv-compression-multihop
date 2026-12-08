"""Generate the relation-family items in data/two_hop_relations.jsonl (Qwen2.5 template runs and Qwen3 checks).

Like generate_data.py, but each item uses one of several relation families (see RELATIONS) for its two facts and
all its distractors, and records it in config["relation"]:
    father_work        "<A>'s father is <B>."      "<B> works at <C>."      (the original wording)
    father_work_inv    "<B> is the father of <A>."  "<C> employs <B>."      (same questions, reversed wording)
    mother_city        "<A>'s mother is <B>."      "<B> lives in <C>."      (C is a city)
    manager_school     "<A>'s manager is <B>."     "<B> studied at <C>."    (C is a university)
    mentor_birthplace  "<A>'s mentor is <B>."      "<B> was born in <C>."   (C is a city)
Each item also stores two more wordings of each single-hop question in "paraphrases", which
eval_kv.py --paraphrases asks. generate_data.py --template has more families (pet_food, capital_festival,
founder_hq) and backward questions; this script is kept so the data behind the relations_* results can be rebuilt.

Usage (reproduces data/two_hop_relations.jsonl):
    python generate_relations.py --relations all --n-items 10 --out data/two_hop_relations.jsonl --tokenizer Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import itertools
import json
import os
import random

# Fathers draw from MALE_NAMES only; children draw from both lists.
MALE_NAMES = [
    "Liam", "Owen", "Elias", "Felix", "Jonah", "Caleb", "Silas", "Theo", "Hugo", "Isaac",
    "Miles", "Ezra", "Arlo", "Rowan", "Jasper", "Gideon", "Tobias", "Oscar", "Emmett", "Declan",
    "Nolan", "Ronan", "Victor", "Marcus", "Simon",
]
FEMALE_NAMES = [
    "Mira", "Nora", "Ada", "Iris", "Lena", "Ruth", "Vera", "Clara", "Maya", "Eva",
    "Hazel", "June", "Stella", "Alice", "Ivy", "Leah", "Greta", "Wren", "Lucy", "Freya",
    "Celia", "Daphne", "Esme", "Thea", "Paige",
]
SURNAME_SYLLABLES = [
    "vos", "hal", "quel", "pem", "dax", "tor", "ren", "mal", "skor", "vin", "drel", "lark",
    "thorn", "bric", "fen", "gar", "hol", "kest", "lun", "mor", "nash", "orv", "pell", "quin",
    "rask", "sel", "tav", "ul", "vark", "wex", "yor", "zell",
]
SURNAME_ENDINGS = ["brook", "by", "en", "ett", "ford", "ik", "ley", "mont", "ow", "ski", "ton", "well"]
ORG_SYLLABLES = [
    "tes", "sa", "line", "cor", "vane", "ael", "bri", "dor", "eth", "fal", "gry", "hel",
    "ith", "jun", "kal", "lum", "mer", "nov", "ost", "pra", "qua", "riv", "sol", "tyr",
]
ORG_SUFFIXES = [
    "Labs", "Institute", "Systems", "Group", "Works", "Analytics", "Foundry", "Collective",
    "Dynamics", "Partners", "Studios", "Robotics",
]

CITY_ENDINGS = ["ford", "haven", "moor", "gard", "wick", "stead", "vale", "mere", "holm", "crest"]
UNIVERSITY_FORMS = ["University of {}", "{} College", "{} Polytechnic", "{} Academy"]

# A template family: fact1 links A to the bridge entity B, fact2 links B to the answer C.
# b_pool: which people can be B ("male", "female" or "any"); c_pool: what C is ("org", "city" or "university").
# paraphrases: two more wordings of each single-hop question, same keys as in eval_kv.py.
RELATIONS = {
    "father_work": dict(
        fact1="{a}'s father is {b}.", fact2="{b} works at {c}.",
        hop1="Who is {a}'s father?", hop2="Where does {b} work?", two_hop="Where does {a}'s father work?",
        b_pool="male", c_pool="org",
        paraphrases={"hop1_p1": "Who is the father of {a}?", "hop1_p2": "What is the name of {a}'s father?",
                     "hop2_p1": "Which company does {b} work at?", "hop2_p2": "What is the name of {b}'s employer?"}),
    # Same relations, but the bridge entity B comes first in fact1 and C comes first in fact2.
    "father_work_inv": dict(
        fact1="{b} is the father of {a}.", fact2="{c} employs {b}.",
        hop1="Who is {a}'s father?", hop2="Where does {b} work?", two_hop="Where does {a}'s father work?",
        b_pool="male", c_pool="org",
        paraphrases={"hop1_p1": "Who is the father of {a}?", "hop1_p2": "What is the name of {a}'s father?",
                     "hop2_p1": "Which company does {b} work at?", "hop2_p2": "What is the name of {b}'s employer?"}),
    "mother_city": dict(
        fact1="{a}'s mother is {b}.", fact2="{b} lives in {c}.",
        hop1="Who is {a}'s mother?", hop2="Where does {b} live?", two_hop="Where does {a}'s mother live?",
        b_pool="female", c_pool="city",
        paraphrases={"hop1_p1": "Who is the mother of {a}?", "hop1_p2": "What is the name of {a}'s mother?",
                     "hop2_p1": "Which city does {b} live in?", "hop2_p2": "What is the name of the city {b} lives in?"}),
    "manager_school": dict(
        fact1="{a}'s manager is {b}.", fact2="{b} studied at {c}.",
        hop1="Who is {a}'s manager?", hop2="Where did {b} study?", two_hop="Where did {a}'s manager study?",
        b_pool="any", c_pool="university",
        paraphrases={"hop1_p1": "Who is the manager of {a}?", "hop1_p2": "What is the name of {a}'s manager?",
                     "hop2_p1": "Which school did {b} study at?", "hop2_p2": "What is the name of the school {b} attended?"}),
    "mentor_birthplace": dict(
        fact1="{a}'s mentor is {b}.", fact2="{b} was born in {c}.",
        hop1="Who is {a}'s mentor?", hop2="Where was {b} born?", two_hop="Where was {a}'s mentor born?",
        b_pool="any", c_pool="city",
        paraphrases={"hop1_p1": "Who is the mentor of {a}?", "hop1_p2": "What is the name of {a}'s mentor?",
                     "hop2_p1": "In which city was {b} born?", "hop2_p2": "What is the name of {b}'s birthplace?"}),
}


def make_person_pools():
    """Return {"any", "male", "female"} -> list of people. Children are drawn from "any"."""
    surnames = [s.capitalize() + e for s, e in itertools.product(SURNAME_SYLLABLES, SURNAME_ENDINGS)]
    males = [f"{f} {s}" for f, s in itertools.product(MALE_NAMES, surnames)]
    females = [f"{f} {s}" for f, s in itertools.product(FEMALE_NAMES, surnames)]
    return {"any": males + females, "male": males, "female": females}


def make_answer_pools():
    """Return {"org", "city", "university"} -> list of fictional names."""
    prefixes = [(a + b).capitalize() for a, b in itertools.permutations(ORG_SYLLABLES, 2)]
    cities = [p + e for p, e in itertools.product(prefixes, CITY_ENDINGS)]
    return {
        "org": [f"{p} {s}" for p, s in itertools.product(prefixes, ORG_SUFFIXES)],
        "city": cities,
        "university": [form.format(p) for p, form in itertools.product(prefixes, UNIVERSITY_FORMS)],
    }


def build_item(rng, people, answers, relation, target, n_distractors, pos_pair, order):
    # Every person and answer in a document is unique, so each question has exactly one answer.
    rel = RELATIONS[relation]
    bridges = rng.sample(people[rel["b_pool"]], 1 + n_distractors)
    taken = set(bridges)
    children = []
    while len(children) < 1 + n_distractors:
        p = rng.choice(people["any"])
        if p not in taken:
            taken.add(p)
            children.append(p)
    distractor_answers = rng.sample([o for o in answers[rel["c_pool"]] if o != target], n_distractors)
    a, b = children[0], bridges[0]
    fact1, fact2 = rel["fact1"].format(a=a, b=b), rel["fact2"].format(b=b, c=target)

    sentences = []
    for i in range(n_distractors):
        da, db = children[1 + i], bridges[1 + i]
        sentences += [rel["fact1"].format(a=da, b=db), rel["fact2"].format(b=db, c=distractor_answers[i])]
    rng.shuffle(sentences)

    # Insert the later fact first so the earlier index stays valid.
    first, second = (fact1, fact2) if order == "forward" else (fact2, fact1)
    n = len(sentences)
    idx_first, idx_second = round(pos_pair[0] * n), round(pos_pair[1] * n)
    sentences.insert(idx_second, second)
    sentences.insert(idx_first, first)

    context, spans = "", {}
    for s in sentences:
        if context:
            context += " "
        if s in (fact1, fact2):
            spans["fact1_span" if s == fact1 else "fact2_span"] = [len(context), len(context) + len(s)]
        context += s

    return {
        "context": context,
        "hop1": {"q": rel["hop1"].format(a=a), "a": b},
        "hop2": {"q": rel["hop2"].format(b=b), "a": target},
        "two_hop": {"q": rel["two_hop"].format(a=a), "a": target},
        "paraphrases": {key: [key.split("_")[0], q.format(a=a, b=b)] for key, q in rel["paraphrases"].items()},
        **spans,
        "entities": {"a": a, "b": b, "c": target},
        "config": {"n_distractors": n_distractors, "pos_pair": list(pos_pair), "order": order, "relation": relation},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-items", type=int, default=100, help="items per configuration")
    parser.add_argument("--n-distractors", type=int, nargs="+", default=[25, 50, 100, 200],
                        help="number of distractor chains (controls length; ~20 tokens per chain)")
    parser.add_argument("--pos-pairs", nargs="+", default=["0.1,0.9", "0.1,0.5", "0.5,0.9", "0.45,0.55"],
                        help="relative positions of the earlier and later supporting fact")
    parser.add_argument("--orders", nargs="+", default=["forward", "reverse"], choices=["forward", "reverse"],
                        help="forward: fact1 (father) comes before fact2 (works at)")
    parser.add_argument("--relations", nargs="+", default=["father_work"], choices=[*RELATIONS, "all"],
                        help="template families; --n-items items are made per family and configuration")
    parser.add_argument("--tokenizer", default=None, help="optional HF tokenizer to record n_tokens per item")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/two_hop_relations.jsonl")
    args = parser.parse_args()

    relations = list(RELATIONS) if "all" in args.relations else list(dict.fromkeys(args.relations))
    rng = random.Random(args.seed)
    people, answers = make_person_pools(), make_answer_pools()
    pos_pairs = [tuple(sorted(float(x) for x in p.split(","))) for p in args.pos_pairs]
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    # Cycle through each shuffled answer pool so every answer is used about equally often. Pools are shuffled in
    # RELATIONS order, so the default (father_work only) draws the same random numbers as before --relations existed.
    answer_cycles = {}
    for pool in dict.fromkeys(RELATIONS[r]["c_pool"] for r in RELATIONS if r in relations):
        answer_cycles[pool] = itertools.cycle(rng.sample(answers[pool], len(answers[pool])))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    count, token_counts = 0, {n_d: [] for n_d in args.n_distractors}
    with open(args.out, "w") as f:
        for relation, n_d, pos_pair, order in itertools.product(relations, args.n_distractors, pos_pairs, args.orders):
            for _ in range(args.n_items):
                target = next(answer_cycles[RELATIONS[relation]["c_pool"]])
                item = build_item(rng, people, answers, relation, target, n_d, pos_pair, order)
                item["id"] = count
                if tokenizer is not None:
                    item["n_tokens"] = len(tokenizer(item["context"])["input_ids"])
                    token_counts[n_d].append(item["n_tokens"])
                f.write(json.dumps(item) + "\n")
                count += 1
    print(f"wrote {count} items to {args.out} ({len(people['any'])} person names; "
          + ", ".join(f"{len(v)} {k} names" for k, v in answers.items()) + " available)")
    if tokenizer is not None:
        for n_d in args.n_distractors:
            print(f"  {n_d} distractors -> {round(sum(token_counts[n_d]) / len(token_counts[n_d]))} tokens on average")


if __name__ == "__main__":
    main()
