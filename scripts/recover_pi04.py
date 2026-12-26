"""Recover the interrupted first best publication of a PI04 shared16 epoch, offline."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llin_verl.pi_v8_checkpoints import select, validation_summary, verify_checkpoint


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_batches(files, prompts, order, step):
    """Fastest-K can reorder prompts within each batch, never across batches."""
    require(len(set(prompts)) == len(prompts) == len(order) and
            sorted(order) == list(range(len(prompts))), "unexpected training permutation")
    version = 0
    for batch, path in enumerate(files, 1):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        require(len(rows) == 32 and all(r["step"] == batch and r["pi_v8_behavior_version"] == version
                                        for r in rows), f"wrong batch or policy at {batch}")
        counts = Counter(r["input"] for r in rows)
        require(len(counts) == 4 and set(counts.values()) == {8}, f"incomplete batch {batch}")
        expected = order[4 * (batch - 1):4 * batch]
        found = [[i for i in expected if prompts[i] in text] for text in counts]
        require(sorted(found) == sorted([i] for i in expected), f"prompt mismatch at batch {batch}")
        version += int(any(r["trajectory_active_response_tokens"] > 0 for r in rows))
    require(version == step, "optimizer step does not match consumed batches")


def recover_cursor(raw, files, prompts, step):
    """Verify the saved prefetch frontier and replay a second snapshot at the commit point."""
    import torch
    from torchdata.stateful_dataloader import StatefulDataLoader
    from torchdata.stateful_dataloader.sampler import RandomSampler

    def loader():
        sampler = RandomSampler(range(800), generator=torch.Generator().manual_seed(20261214))
        return StatefulDataLoader(range(800), batch_size=1, num_workers=4, drop_last=True, sampler=sampler)

    def suffix(state):
        data = loader()
        data.load_state_dict(deepcopy(state))
        return [int(row[0]) for row in data]

    used = len(files) * 4
    snap = raw["_snapshot"]
    cursor = snap["_snapshot_step"]
    require(raw["_steps_since_snapshot"] == 0 and used <= cursor < 800, "unsupported prefetch state")
    data = loader()
    it = iter(data)
    prefix = [int(next(it)[0]) for _ in range(used)]
    recovered = deepcopy(data.state_dict())
    dst = recovered["_snapshot"]["_main_snapshot"]
    src = snap["_main_snapshot"]
    dst["_base_seed"] = src["_base_seed"]
    require(snap["_worker_snapshots"] == recovered["_snapshot"]["_worker_snapshots"],
            "stateful worker cannot be rewound safely")
    for main, count in ((src, cursor), (dst, used)):
        s = main["_sampler_iter_state"]
        require(main["_num_workers"] == 4 and main["_sampler_iter_yielded"] == s["samples_yielded"]
                == s["sampler_iter_state"]["yielded"] == count, "sampler counters disagree")
    require(torch.equal(src["_sampler_iter_state"]["sampler_iter_state"]["generator"],
                        dst["_sampler_iter_state"]["sampler_iter_state"]["generator"]), "shuffle state changed")
    remaining = [int(row[0]) for row in it]
    check_batches(files, prompts, prefix + remaining, step)
    require(suffix(raw) == remaining[cursor - used:] and suffix(recovered) == remaining,
            "recovered stream differs from uninterrupted epoch")
    return recovered, dict(step=step, batches=len(files), consumed=used, raw_cursor=cursor,
                           remaining=len(remaining), next4=remaining[:4], seed=20261214)


def promote(prior, selection, bundle, stage, step):
    import pyarrow.parquet as pq
    import torch

    index = selection / "index.json"
    state = json.loads(index.read_text())
    groups = json.loads((prior / "inputs/validation_groups.json").read_text())
    initial, current = [validation_summary(prior / "validation" / f"{n}.jsonl", n, groups=groups)
                        for n in (0, step)]
    require(state["history"] == [initial] and not state["best"] and not state["changes"],
            "expected only the initial validation")
    update = select(state, current, state["change_pp"], state["keep"])
    update["run"] = state["run"]
    require(not update["changes"], "pending analysis checkpoint requires separate recovery")
    dest = selection / update["best"]["path"]
    require(stage.parent == dest.parent and stage.name.startswith(".pi-best-") and not stage.is_symlink()
            and not dest.exists() and not (stage / ".pi-owner").exists(), "unexpected staging directory")
    verify_checkpoint(stage, step, True)
    train = prior / "inputs/train.parquet"
    require(digest(train) == digest(bundle / "train.parquet"), "training input changed")
    prompts = [p[-1]["content"] for p in pq.read_table(train, columns=["prompt"])["prompt"].to_pylist()]
    files = sorted((prior / "rollouts").glob("*.jsonl"), key=lambda f: int(f.stem))
    require([int(p.stem) for p in files] == list(range(1, len(files) + 1)), "rollout gap")
    cursor = stage / "data.pt"
    raw = torch.load(cursor, map_location="cpu", weights_only=True)
    corrected, audit = recover_cursor(raw, files, prompts, step)
    audit["inputs"] = {p.name: digest(p) for p in (prior / "inputs").iterdir() if p.is_file()}
    audit["raw_sha256"] = digest(cursor)
    temp = stage / "data.corrected.pt"
    with temp.open("xb") as stream:
        torch.save(corrected, stream)
    audit["cursor_sha256"] = digest(temp)
    backup = stage / "data.prefetched.pt"
    backup.hardlink_to(cursor)
    temp.replace(cursor)
    (stage / "pi04_resume.json").write_text(json.dumps(audit, indent=2))
    (stage / ".pi-owner").write_text(state["run"])
    verify_checkpoint(stage, step, True)
    candidate = selection / ".index-recovery.json"
    with candidate.open("x") as stream:
        json.dump(update, stream, indent=2)
    stage.rename(dest)
    candidate.replace(index)
    print("[PI04_RECOVERED]", json.dumps(audit), flush=True)


if __name__ == "__main__":
    promote(Path("/prior"), Path("/selection"), Path("/bundle"), Path(sys.argv[1]), int(sys.argv[2]))
