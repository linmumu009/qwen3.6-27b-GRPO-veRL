"""Project only the original input fingerprints and deployed trainer file hashes."""

import hashlib
import json
import re
from pathlib import Path

SPANS = (
    ("A", "pi-v8-fields-step15-grpo-full-20261217-01", "r1", 1, 55),
    ("B", "pi-v8-fields-step15-grpo-resume50-20261218-01", "r2", 56, 120),
    ("C", "pi-v8-fields-step15-grpo-resume110-20261221-01", "r1", 121, 184),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    files, script, users, layout = {}, {}, {}, {}
    for tag, name, folder, start, end in SPANS:
        program = Path(name)/"work"/"scripts"/"patch_verl_grpo_strict_variance_gate.py"
        if program.is_file():
            data = program.read_bytes()
            script[str(program)] = (len(data), digest(data))
        for batch in range(start, end+1):
            path = Path(name)/"output"/folder/"rollouts"/(str(batch)+".jsonl")
            data = path.read_bytes()
            files[tag+str(batch)] = digest(data)
            prompts = list(dict.fromkeys(json.loads(line)["input"] for line in data.splitlines() if line.strip()))
            if len(prompts) != 4:
                raise ValueError("Original prompt count")
            for i, prompt in enumerate(prompts, 1):
                user = re.findall(r"(?:<\|im_start\|>|\n)user\n(.*?)(?:<\|im_end\|>|\nassistant\n)", prompt, re.S)
                if i == 1 and batch == start:
                    layout[tag] = [len(user), len(prompt), len(prompt.splitlines()),
                                   [len(line) for line in prompt.splitlines()[:8]],
                                   {k: prompt.count(k) for k in ("<|im_start|>", "<|im_end|>", "user", "assistant",
                                                                "\nuser\n", "\nassistant\n", "user\n", "\n\n")}]
                users[tag+str(4*(batch-start)+i)] = [digest(prompt.encode())[:16],
                                                     [digest(v.encode()) for v in user]]
    print(json.dumps(dict(users=users, script=script, files=files, layout=layout),
                     sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
