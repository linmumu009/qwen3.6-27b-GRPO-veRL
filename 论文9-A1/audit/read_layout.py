"""Read the archived output characters only. Starting directory is the stored runs/ root.

Record token identity before redaction without accepting or rejecting an answer.
Issue no queries, model calls or verdicts. No part of the old verifier is invoked.
"""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

SPANS = (
    ("A", "pi-v8-fields-step15-grpo-full-20261217-01", "r1", 1, 65),
    ("B", "pi-v8-fields-step15-grpo-resume50-20261218-01", "r2", 56, 132),
    ("C", "pi-v8-fields-step15-grpo-resume110-20261221-01", "r1", 121, 184),
)
LEXEME = re.compile(r'"(?:[^"\\]|\\.)*"|[{}\[\]:,]|[^ \r\n\t"{}\[\]:,]+')
ORDER = {"ORDER", "BY", "ASC", "DESC", "LIMIT", "OFFSET", "SELECT", "FROM", "GROUP",
         "MAX", "MIN", "AVG", "COUNT", "SUM", "NULLS", "LAST", "FIRST", "OVER"}


def suffix(out):
    if "</think>" in out:
        x = out.rsplit("</think>", 1)[1]
        if x.strip() and "<tool_" not in x and "<think>" not in x and "</tool_" not in x:
            return x
    return None


def tokens(x):
    if not x:
        return None
    try:
        json.loads(x)
    except ValueError:
        return None
    # Keep complete literal strings, escapes, numbers, delimiters, key order and punctuation.
    return tuple(LEXEME.findall(x))


def local_codes(items):
    index = {}
    return [index.setdefault(t, len(index)+1) if t is not None else 0 for t in items]


def fragments(out):
    display = []
    calls = re.findall(r"<tool_call>.*?</tool_call>", out, re.S)
    for call in calls:
        parts = []
        for clause in re.findall(r"(?i)\border\s+by\b[^<;]{0,110}", call):
            words = re.findall(r"(?u)\w+|[(),]", clause)
            parts.append(" ".join(w.upper() if w.upper() in ORDER or w in "()," else "?" for w in words))
        display.append(parts)
    return display


def main():
    fingerprints, items, orders = {}, {}, {}
    prompts = defaultdict(list)
    for k, directory, folder, start, end in SPANS:
        for b in range(start, end+1):
            path = Path(directory)/"output"/folder/"rollouts"/(str(b)+".jsonl")
            blob = path.read_bytes()
            fingerprints[k+str(b)] = hashlib.sha256(blob).hexdigest()
            block = defaultdict(list)
            for row in blob.splitlines():
                if row.strip():
                    r = json.loads(row)
                    block[r["input"]].append(r["output"])
            if len(block) != 4:
                raise ValueError("Batch size")
            for j, (q, outs) in enumerate(block.items(), 1):
                if len(outs) != 8:
                    raise ValueError("Group size")
                key = k+str(4*(b-start)+j)
                endings = list(map(suffix, outs))
                items[key] = [local_codes(endings), local_codes(map(tokens, endings))]
                prompts[q].append((b, key, endings))
                if key in ("A17", "C13", "C27", "C38", "C97", "C122", "C146",
                           "C148", "C180", "C182", "C238"):
                    orders[key] = list(map(fragments, outs))
    joint = []
    for pair in prompts.values():
        if len(pair) == 1:
            continue
        (b, older, x), (c, newer, y) = pair
        if b != c:
            raise ValueError("Unmatched overlap")
        joint.append([older, newer, local_codes(x+y), local_codes(map(tokens, x+y))])
    print(json.dumps(dict(groups=items, joint=joint, files=fingerprints, orders=orders),
                     sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
