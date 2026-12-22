"""Verify the immutable PI v8 reference export before Ray or model initialization."""

import hashlib
import json
import sys
from pathlib import Path


# huawei-05, llin-qwen36-base-short-tool-sft-reasoning-20261211-2epoch-01/hf_step_15
METADATA = {
    "llin_export_manifest.json": "277948546e13a6318efa25c97307a41386181fd0fca002f43226517790deae1f",
    "config.json": "43eee23b0489ed1769bf2d49438015728ad686bef55d4aecb18a3a1ce840d6da",
    "model.safetensors.index.json": "4f74a3f34f73b536ea26cbc3596be1ca44c433ca34b2e1df7ea2b62ea3708975",
}
# sha256sum *.safetensors | sha256sum with filenames sorted in ASCII order.
WEIGHTS = "db450f0fbca9315c3bff34efd56da38992cbaee36be32ae496310957f7b1fe7a"


def verify_step15(root: Path) -> None:
    for name, expected in METADATA.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"SFT Step 15 reference mismatch: {name}")
    index = json.loads((root / "model.safetensors.index.json").read_bytes())
    names = sorted(set(index["weight_map"].values()))
    if sorted(p.name for p in root.glob("*.safetensors")) != names:
        raise ValueError("SFT Step 15 reference has missing or unexpected weight shards")
    checksum = hashlib.sha256()
    for name in names:
        digest = hashlib.sha256()
        with (root / name).open("rb") as shard:
            for block in iter(lambda: shard.read(8 * 1024 * 1024), b""):
                digest.update(block)
        checksum.update(f"{digest.hexdigest()}  {name}\n".encode("ascii"))
    if checksum.hexdigest() != WEIGHTS:
        raise ValueError("SFT Step 15 reference weights mismatch")


if __name__ == "__main__":
    verify_step15(Path(sys.argv[1]))
    print(f"Verified frozen SFT Step 15 reference, weights digest {WEIGHTS}")
