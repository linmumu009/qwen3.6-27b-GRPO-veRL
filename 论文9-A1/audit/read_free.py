"""Read only the 65 previously archived free-text batches in the original runs/ directory.

Keep stored scalars, a user-message fingerprint and the punctuation of masked
terminal responses. Do not request scores or run the verifier.
"""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

DIRECTORY = Path("pi-v8-step15-grpo-full-20261216-01/output/r2/rollouts")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tail(text):
    if "</think>" in text:
        answer = text.rsplit("</think>", 1)[1]
        if answer.strip() and not any(s in answer for s in ("<tool_", "<think>", "</tool_")):
            return answer
    return None


def mask(items):
    # Literal identifiers only within a single group. Neither private text nor
    # private numbers can survive this whitelist.
    keys = {}

    def sub(m):
        return "v" + str(keys.setdefault(m[0], len(keys)+1))

    keep = r'[^ \t\r\n,.:!?，。、：！？；（）“”]+'
    out = [re.sub(keep, sub, t) if t else None for t in items]
    if any((x == y) != (u == v) for x, u in zip(items, out) for y, v in zip(items, out)):
        raise ValueError("Redaction changed an identity")
    return out


def main():
    records, files = [], {}
    for batch in range(1, 66):
        data = (DIRECTORY / (str(batch)+".jsonl")).read_bytes()
        files[str(batch)] = sha(data)
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        groups = defaultdict(list)
        for j, row in enumerate(rows, 1):
            groups[row["input"]].append(j)
        if len(groups) != 4 or any(len(s) != 8 for s in groups.values()):
            raise ValueError("Unexpected batch size")
        for prompt, indices in groups.items():
            user = re.findall(r"(?:<\|im_start\|>|\n)user\n(.*?)(?:<\|im_end\|>|\nassistant\n)", prompt, re.S)
            if len(user) != 1:
                raise ValueError("Missing user message")
            q = [rows[i-1] for i in indices]
            scores = [[r[k] for k in ("trajectory_advantage_mean", "trajectory_return_mean",
                                     "trajectory_total_response_tokens", "success", "train_mask")] for r in q]
            if not all(isinstance(t, (int, float)) for group in scores for t in group):
                raise ValueError("Non-numeric field")
            masked = mask([tail(r["output"]) for r in q])
            prefix, separator, task = user[0].partition("任务：")
            if not separator or not task:
                raise ValueError("No task text")
            scalars = [[int(t) if int(t) == t else t for t in record] for record in scores]
            records.append([batch, sha(prompt.encode())[:16], sha(user[0].encode()), indices, scalars, masked,
                            sha((prefix+separator).encode()), sha(task.encode()), len(prefix+separator)])
    print(json.dumps(dict(files=files, groups=records), ensure_ascii=True,
                     sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
