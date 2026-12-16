"""Prepare the answer-only diagnostic from exactly the same pilot code and sample."""
from pathlib import Path
import shutil

out = Path("direct")
out.mkdir(exist_ok=True)
src = Path("evaluate.py").read_text()
assert src.count('kv.COT_QUESTION_TEMPLATE') == 2 and src.count('LIMIT = 160') == 1
src = src.replace('LIMIT = 160', r"""LIMIT = 16
DIRECT = '\n\nQuestion: {q}\nAnswer with only the location name, no other words.'""")
src = src.replace('kv.COT_QUESTION_TEMPLATE','DIRECT')
(out / 'evaluate.py').write_text(src)
for file in ('score.py','items.jsonl'):
    shutil.copyfile(file, out / file)
