"""Generate synthetic paired single-hop / two-hop questions over fictional entities.

Each item is a chain A -> B -> C stated by two fact sentences, hidden among distractor chains written with the
same two templates. With the default template (father_work):
    fact1: "<A>'s father is <B>."
    fact2: "<B> works at <C>."

Forward questions (A is given, as in the original runs):
    hop1:    "Who is <A>'s father?"            -> B
    hop2:    "Where does <B> work?"            -> C
    two_hop: "Where does <A>'s father work?"   -> C
Backward questions (C is given; b_hop1 uses fact 2, b_hop2 uses fact 1):
    b_hop1:    "Who works at <C>?"               -> B
    b_hop2:    "Whose father is <B>?"            -> A
    b_two_hop: "Whose father works at <C>?"      -> A

--template picks another pair of relations (see TEMPLATES): pet_food, capital_festival or founder_hq. All
entities are invented, so the answers can only come from the document. Within a document every entity is
unique, so each question, forward or backward, has exactly one answer. father_work with the default seed
reproduces data/two_hop.jsonl exactly (plus the backward questions and the "template" field).

Usage:
    python generate_data.py --out data/two_hop.jsonl
    python generate_data.py --template pet_food --n-items 10 --out data/templates/pet_food.jsonl
    python generate_data.py --n-items 200 --n-distractors 20 50 100 --tokenizer Qwen/Qwen2.5-1.5B-Instruct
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
DOG_CONSONANTS = "bdfgklmnprstvz"
DOG_VOWELS = "aeiou"
FOOD_STYLES = [
    "smoked", "roasted", "pickled", "candied", "grilled", "braised", "salted", "spiced",
    "honeyed", "steamed", "buttered", "glazed", "toasted", "stewed", "baked", "minced",
]
FOOD_BASES = [
    "eel", "duck", "plums", "barley", "figs", "lentils", "quince", "sardines", "chestnuts",
    "turnips", "herring", "squash", "oatcakes", "mussels", "apricots", "radishes", "venison", "dumplings",
]
COUNTRY_STEMS = [
    "Vel", "Tor", "Ash", "Bren", "Cald", "Dur", "Esk", "Fal", "Gor", "Hald", "Istr", "Jor",
    "Kel", "Lor", "Marv", "Nor", "Oss", "Pel", "Ryn", "Sar", "Tev", "Ulm", "Var", "Zan",
]
COUNTRY_ENDINGS = ["mora", "dia", "vania", "heim", "esh", "ovia", "ara", "enne", "oria", "and"]
CITY_STEMS = [
    "Tar", "Bel", "Cor", "Dren", "Fen", "Gal", "Hol", "Kar", "Lin", "Mel", "Ner", "Ost",
    "Pra", "Quel", "Ros", "Sil", "Thal", "Ul", "Wen", "Yar", "Zor", "Brin", "Cael", "Dov",
]
CITY_ENDINGS = ["sk", "holm", "burg", "port", "grad", "ford", "wick", "mere", "haven", "crest"]
FESTIVAL_WORDS = [
    "Lantern", "Copper", "Ember", "Silver", "Willow", "Thunder", "Amber", "Frost", "Saffron", "Velvet",
    "Iron", "Moss", "Coral", "Cinder", "Juniper", "Heron", "Bramble", "Lotus", "Falcon", "Marble",
    "Indigo", "Thistle", "Cobalt", "Hazel", "Pine", "Raven", "Tide", "Quartz", "Ivory", "Sable",
]
FESTIVAL_KINDS = ["Festival", "Fair", "Carnival", "Parade", "Regatta", "Gala", "Feast", "Games"]

# Each template names the pools A, B and C come from and gives the two facts and the six questions.
TEMPLATES = {
    "father_work": {
        "pools": ("persons", "males", "orgs"),
        "fact1": "{a}'s father is {b}.",
        "fact2": "{b} works at {c}.",
        "hop1": "Who is {a}'s father?",
        "hop2": "Where does {b} work?",
        "two_hop": "Where does {a}'s father work?",
        "b_hop1": "Who works at {c}?",
        "b_hop2": "Whose father is {b}?",
        "b_two_hop": "Whose father works at {c}?",
    },
    "pet_food": {
        "pools": ("persons", "dogs", "foods"),
        "fact1": "{a}'s dog is named {b}.",
        "fact2": "{b} loves eating {c}.",
        "hop1": "What is the name of {a}'s dog?",
        "hop2": "What does {b} love eating?",
        "two_hop": "What does {a}'s dog love eating?",
        "b_hop1": "Which dog loves eating {c}?",
        "b_hop2": "Whose dog is named {b}?",
        "b_two_hop": "Whose dog loves eating {c}?",
    },
    "capital_festival": {
        "pools": ("countries", "cities", "festivals"),
        "fact1": "The capital of {a} is {b}.",
        "fact2": "{b} hosts the {c} every year.",
        "hop1": "What is the capital of {a}?",
        "hop2": "Which event does {b} host every year?",
        "two_hop": "Which event does the capital of {a} host every year?",
        "b_hop1": "Which city hosts the {c} every year?",
        "b_hop2": "Which country has {b} as its capital?",
        "b_two_hop": "The capital of which country hosts the {c} every year?",
    },
    "founder_hq": {
        "pools": ("persons", "orgs", "cities"),
        "fact1": "{a} founded {b}.",
        "fact2": "{b} is headquartered in {c}.",
        "hop1": "Which company did {a} found?",
        "hop2": "Where is {b} headquartered?",
        "two_hop": "Where is the company founded by {a} headquartered?",
        "b_hop1": "Which company is headquartered in {c}?",
        "b_hop2": "Who founded {b}?",
        "b_two_hop": "Who founded the company headquartered in {c}?",
    },
}
# (question key, entity it asks for)
QUESTIONS = (("hop1", "b"), ("hop2", "c"), ("two_hop", "c"), ("b_hop1", "b"), ("b_hop2", "a"), ("b_two_hop", "a"))


def make_person_pools():
    """Return (all people, male people); fathers are sampled from the male pool."""
    surnames = [s.capitalize() + e for s, e in itertools.product(SURNAME_SYLLABLES, SURNAME_ENDINGS)]
    males = [f"{f} {s}" for f, s in itertools.product(MALE_NAMES, surnames)]
    females = [f"{f} {s}" for f, s in itertools.product(FEMALE_NAMES, surnames)]
    return males + females, males


def make_org_pool():
    prefixes = [(a + b).capitalize() for a, b in itertools.permutations(ORG_SYLLABLES, 2)]
    return [f"{p} {s}" for p, s in itertools.product(prefixes, ORG_SUFFIXES)]


def drop_substrings(names):
    """Answers are scored by substring match, so no name may contain another name of the same pool."""
    return [n for n in names if not any(n != m and n.lower() in m.lower() for m in names)]


def make_pools():
    persons, males = make_person_pools()
    first_names = {n.lower() for n in MALE_NAMES + FEMALE_NAMES}
    dogs = [(c1 + v1 + c2 + v2).capitalize()
            for c1, v1, c2, v2 in itertools.product(DOG_CONSONANTS, DOG_VOWELS, DOG_CONSONANTS, DOG_VOWELS)]
    return {
        "persons": persons,
        "males": males,
        "orgs": make_org_pool(),
        "dogs": drop_substrings([d for d in dogs if d.lower() not in first_names]),
        "foods": drop_substrings([f"{s} {b}" for s, b in itertools.product(FOOD_STYLES, FOOD_BASES)]),
        "countries": drop_substrings([s + e for s, e in itertools.product(COUNTRY_STEMS, COUNTRY_ENDINGS)]),
        "cities": drop_substrings([s + e for s, e in itertools.product(CITY_STEMS, CITY_ENDINGS)]),
        "festivals": drop_substrings([f"{w} {k}" for w, k in itertools.product(FESTIVAL_WORDS, FESTIVAL_KINDS)]),
    }


ORIGINAL_POOLS = ("persons", "males", "orgs")  # left as they are, so father_work reproduces the original data


def template_pools(template, pools):
    """Pools for one template. A name that occurs inside a name from another pool of the same template (the dog
    Laze in 'glazed', the city Fensk in 'Fenski') or in the template's own wording (a dog named Love in 'loves')
    would be scored correct by substring match, so drop it."""
    names = template["pools"]
    wording = "\n".join(v.lower() for k, v in template.items() if k != "pools")
    out = {}
    for name in names:
        if name in ORIGINAL_POOLS:
            out[name] = pools[name]
            continue
        others = wording + "\n" + "\n".join(x.lower() for other in set(names) - {name} for x in pools[other])
        out[name] = [x for x in pools[name] if x.lower() not in others]
    return out


def build_item(rng, template, pools, target_c, n_distractors, pos_pair, order):
    # Every entity in a document is unique, so each question has exactly one answer.
    # The draws follow the original father_work generator exactly: B first, then A, then the distractor Cs.
    pool_a, pool_b, pool_c = (pools[name] for name in template["pools"])
    bs = rng.sample(pool_b, 1 + n_distractors)
    taken = set(bs)
    as_ = []
    while len(as_) < 1 + n_distractors:
        p = rng.choice(pool_a)
        if p not in taken:
            taken.add(p)
            as_.append(p)
    distractor_cs = rng.sample([x for x in pool_c if x != target_c and x not in taken], n_distractors)
    a, b = as_[0], bs[0]
    fact1 = template["fact1"].format(a=a, b=b)
    fact2 = template["fact2"].format(b=b, c=target_c)

    sentences = []
    for i in range(n_distractors):
        da, db = as_[1 + i], bs[1 + i]
        sentences += [template["fact1"].format(a=da, b=db), template["fact2"].format(b=db, c=distractor_cs[i])]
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

    entities = {"a": a, "b": b, "c": target_c}
    questions = {key: {"q": template[key].format(**entities), "a": entities[ans]} for key, ans in QUESTIONS}
    return {
        "context": context,
        **{key: questions[key] for key in ("hop1", "hop2", "two_hop")},
        **spans,
        "entities": entities,
        "config": {"n_distractors": n_distractors, "pos_pair": list(pos_pair), "order": order},
        **{key: questions[key] for key in ("b_hop1", "b_hop2", "b_two_hop")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", default="father_work", choices=sorted(TEMPLATES))
    parser.add_argument("--n-items", type=int, default=100, help="items per configuration")
    parser.add_argument("--n-distractors", type=int, nargs="+", default=[25, 50, 100, 200],
                        help="number of distractor chains (controls length; ~20 tokens per chain)")
    parser.add_argument("--pos-pairs", nargs="+", default=["0.1,0.9", "0.1,0.5", "0.5,0.9", "0.45,0.55"],
                        help="relative positions of the earlier and later supporting fact")
    parser.add_argument("--orders", nargs="+", default=["forward", "reverse"], choices=["forward", "reverse"],
                        help="forward: fact1 (A -> B) comes before fact2 (B -> C)")
    parser.add_argument("--tokenizer", default=None, help="optional HF tokenizer to record n_tokens per item")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/two_hop.jsonl")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    template = TEMPLATES[args.template]
    pools = template_pools(template, make_pools())
    pos_pairs = [tuple(sorted(float(x) for x in p.split(","))) for p in args.pos_pairs]
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    # Cycle through a shuffled pool of C so every forward answer is used about equally often.
    pool_c = pools[template["pools"][2]]
    answer_cycle = itertools.cycle(rng.sample(pool_c, len(pool_c)))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    count, token_counts = 0, {n_d: [] for n_d in args.n_distractors}
    with open(args.out, "w") as f:
        for n_d, pos_pair, order in itertools.product(args.n_distractors, pos_pairs, args.orders):
            for _ in range(args.n_items):
                item = build_item(rng, template, pools, next(answer_cycle), n_d, pos_pair, order)
                item["id"] = count
                item["template"] = args.template
                if tokenizer is not None:
                    item["n_tokens"] = len(tokenizer(item["context"])["input_ids"])
                    token_counts[n_d].append(item["n_tokens"])
                f.write(json.dumps(item) + "\n")
                count += 1
    sizes = ", ".join(f"{name} {len(pools[name])}" for name in template["pools"])
    print(f"wrote {count} {args.template} items to {args.out} (pool sizes: {sizes})")
    if tokenizer is not None:
        for n_d in args.n_distractors:
            print(f"  {n_d} distractors -> {round(sum(token_counts[n_d]) / len(token_counts[n_d]))} tokens on average")


if __name__ == "__main__":
    main()
