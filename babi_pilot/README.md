# bAbI Tasks 1–3

We evaluated Qwen2.5-7B-Instruct on 100 distinct test stories per task.
All cache conditions and both prompts used the same 300 questions.
The tables show final-location accuracy, including unanswered questions in the denominator.

## Direct answers

| Task | Full | Random eviction (25%) | KIVI-style 4-bit | KIVI-style 2-bit |
|---|---:|---:|---:|---:|
| 1 · Person's location | 99% | 84% | 99% | 94% |
| 2 · Object's location | 57% | 47% | 57% | 52% |
| 3 · Object's previous location | 24% | 24% | 23% | 19% |

With 4-bit quantization, accuracy stayed within one percentage point of the full cache.
On Task 3, random eviction changed which questions the model got right. It lost nine
correct answers and gained nine. The tasks differ in both question type and context
length, so these comparisons cannot isolate the effect of the number of supporting facts.

[Summary](direct/results.csv) · [Paired changes](direct/paired.csv) · [Scores](direct/scored.csv) · [Predictions](direct/answers.jsonl)

## Chain of thought

| Task | Full | Random eviction (25%) | KIVI-style 4-bit | KIVI-style 2-bit |
|---|---:|---:|---:|---:|
| 1 | 73% | 76% | 70% | 55% |
| 2 | 19% | 24% | 16% | 20% |
| 3 | 13% | 9% | 13% | 12% |

We first ran the project's chain-of-thought prompt with a 160-token limit.
With the full cache, 61 Task 2 responses and 52 Task 3 responses reached the limit.
We then added a separate diagnostic with a 16-token limit and the instruction
“Answer with only the location name, no other words.”

The original substring scorer searches the entire response if the model omits
`Answer:`. On Task 2 with the full cache, it credited 73 answers, including
54 that mentioned the correct location in the reasoning without giving a correct
final answer. We therefore scored the final location separately.

[Summary](results.csv) · [Paired changes](paired.csv) · [Scores](scored.csv) · [Predictions](answers.jsonl)

## Method

- We sampled 100 of 200 stories per English test file without replacement using
  `random.Random(42 + task)`. We selected one question per story, with 20 examples
  at each of the five question positions. The model saw only the preceding
  statements, with line numbers, earlier questions and supporting fact IDs removed.
- We used greedy decoding in bfloat16 on an RTX A5000. Each story was prefilled
  and compressed separately before padding for batched decoding. RandomPress used
  one draw per example seeded by its ID. KIVI-style fake quantization used
  per-channel keys in 32-token groups and per-token values.
- `correct` accepts a single normalized location on the last line or a unique
  location on the first line after the last `Answer:` marker. For Task 3 we
  ignore a trailing “before” clause that repeats the question's destination
  when the preceding phrase contains a location. We refined the parsing rules
  after inspecting model outputs. `exact` requires the normalized location alone.
  The two scores agree on all 1,200 direct responses. `substring` in the summary
  reports the original scorer. Slurm progress logs print `exact`.
- `delta_pp` is the change from full-cache accuracy in percentage points.
  The 95% percentile intervals use a paired bootstrap stratified by question
  position. They reflect story sampling for the observed masks. There are no
  paired single-hop probes for these stories, so we report no composition-failure rate.

## Reproduce

Run the following from `babi_pilot/` with Python 3.10 or later.
The saved predictions can be checked without a GPU. The setup script generates
the direct variant from the same evaluation code and copies the sample into `direct/`.

```bash
python3 check_stories.py
python3 analyze.py
python3 setup_direct.py
(cd direct && python3 ../analyze.py)
```

To regenerate the sample, run `python3 prepare.py /path/to/babi-kaggle.zip`.
For inference, use the [project environment](../README.md#setup) with the model
already cached in `hf_cache/`. After running the setup script above, submit
the two jobs from `babi_pilot/` on Nexus.

```bash
sbatch run.sbatch --out rerun.jsonl
(cd direct && sbatch --export=ALL,KV_ROOT="$(cd ../.. && pwd)" ../run.sbatch --out rerun.jsonl)
```

Once both jobs finish, summarize their outputs separately.

```bash
python3 analyze.py --file rerun.jsonl --dest rerun
(cd direct && python3 ../analyze.py --file rerun.jsonl --dest rerun)
```

Each `answers.jsonl.meta.json` records the model revision, package versions and
file hashes from the original run. The Nexus copy of `eval_kv.py` had a different
file hash from the main branch. The prompt, cache, quantization and decoding
helpers used here matched the main branch at `cf70908`.

## Data

[The bAbI tasks, v1.2](https://www.kaggle.com/datasets/roblexnana/the-babi-tasks-for-nlp-qa-system)
© 2015–present Facebook, Inc. The [sample](items.jsonl) contains selected English
test stories and questions reformatted as JSONL. The data are distributed under
[CC BY 3.0](LICENSE-bAbI.txt). See the [original paper](https://arxiv.org/abs/1502.05698)
for the task definitions.
