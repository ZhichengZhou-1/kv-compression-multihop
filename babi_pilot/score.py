"""Keep the report's scoring and a strict answer-only comparison separate."""
import re
import string

def score(pred, gold):
    text = pred.strip()
    marker = "answer:" in text.lower()
    tail = text[text.lower().rindex("answer:")+7:].strip() if marker else text
    # Reproduce the report, including its whole-output fallback.
    report = gold.lower() in tail.lower()
    # Do not accept incidental mentions in a chain of thought.
    final = (tail if marker else (text.splitlines() or [""])[-1])
    final = final.lower().strip(string.punctuation + " \n\r\t")
    final = re.sub(r'^the\s+', '', final)
    return dict(answer=final, marker=marker, exact=(final == gold.lower()), report=report)
