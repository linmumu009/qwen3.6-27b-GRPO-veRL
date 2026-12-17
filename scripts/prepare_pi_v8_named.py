"""Join a frozen PI question bundle with the separately versioned named-field delivery."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llin_verl.pi_v8_named import NAMED_CONTRACT, expected_submission, strict_json
from llin_verl.pi_v8_reward import CONTRACT, file_digest, sha
from scripts.check_pi_v8_grpo import check_bundle
from scripts.eval_pi_v8_dictionary import NOTE
from scripts.prepare_pi_v8_grpo import GOLD, PLAN, TOOL_NAMES, dump, require, write_text

BASE_SHA = "9e440a143d875d30fc836d24941cfdfaa452cc6bebd1212ca6749a79b1d9397a"
DELIVERY_SHA = "38e1cdd744908beb24997c70c8b00938632b93c223ca19fdc93c5d334f4da15c"
VERSION = "joint_pi_named_fields_v1"
SPLITS = dict(train=800, validation=200)


def read(path):
    return strict_json(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield strict_json(line)


def public_private(folder, split):
    seen = set()
    pairs = {}
    for public, private in zip(rows(folder / f"{split}.jsonl"),
                               rows(folder / "private" / f"{split}.jsonl"), strict=True):
        tid = private["task_id"]
        require(set(public) == {"actor_context", "instruction"}
                and private["input_sha256"] == sha(dump(public)), "public/private hash mismatch")
        require(tid not in pairs and private["split"] == split and private["lineage"] not in seen,
                "duplicate or misplaced delivery")
        seen.add(private["lineage"])
        pairs[tid] = public, private
    return pairs


def convert(base, pair, files, index):
    public, private = pair
    row = deepcopy(base)
    meta = row["extra_info"]
    truth = row["reward_model"]["ground_truth"]
    task = strict_json(truth["payload_json"])
    user = row["prompt"][1]
    header, marker, question = user["content"].partition("\n\n任务：")
    require(row["data_source"] == truth["contract"] == CONTRACT and marker and NOTE not in header
            and header.splitlines()[-1].startswith("- 数据字典：/workspace/schema_dictionary.md")
            and private["task_id"] == meta["task_id"] == task["task_id"] == truth["task_id"]
            and private["split"] == meta["split"] and public["instruction"] == question
            and private["input_sha256"] == sha(dump(public))
            and "sft/" + private["snapshot"] == meta["environment_id"] == task["environment_id"]
            and private["database_sha256"] == task["files"]["logistics.sqlite"] == files["logistics.sqlite"]
            and sha(truth["payload_json"]) == truth["payload_sha256"]
            and task["instruction_sha256"] == meta["instruction_sha256"] == sha(user["content"]),
            "task, split, snapshot or question mismatch")
    rules = public["actor_context"]
    require(rules and not any(x in rules for x in ("query_id", "submit_analysis", "logistics_db",
                                                  "\n\n任务：", private["task_id"])), "unexpected public rules")
    user["content"] = header + NOTE + "\n\n" + rules + marker + question
    meta.update(instruction_sha256=sha(user["content"]), index=index)
    task.update(delivery=private["contract"], files=files, split=private["split"],
                input_sha256=private["input_sha256"], instruction_sha256=meta["instruction_sha256"],
                system_sha256=sha(row["prompt"][0]["content"]))
    expected_submission(task)
    row["data_source"] = truth["contract"] = NAMED_CONTRACT
    truth.update(payload_json=dump(task), payload_sha256=sha(dump(task)))
    return row


def stage(base, out, manifest, patch):
    require(patch["path"] == "schema_dictionary.md", "unexpected dictionary path")
    for name in ("pi_workspace_tools.yaml", "pi_tool_schema.json"):
        shutil.copyfile(base / name, out / name)
    for key, files in manifest["environments"].items():
        for name, digest in list(files.items()):
            path = Path("sandbox/sft") / key / name
            dst = out / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            if name != patch["path"]:
                shutil.copyfile(base / path, dst)
                require(file_digest(dst) == digest, "copy mismatch")
                continue
            text = (base / path).read_text(encoding="utf-8")
            for item in patch["replacements"]:
                require(text.count(item["old"]) == 1, "unexpected dictionary")
                text = text.replace(item["old"], item["new"])
            write_text(dst, text)
            files[name] = file_digest(dst)


def build(base, delivery, out):
    require(file_digest(base / "manifest.json") == BASE_SHA, "unexpected frozen PI bundle")
    require(file_digest(delivery / "manifest.json") == DELIVERY_SHA, "unexpected PI delivery")
    manifest, feed = read(base / "manifest.json"), read(delivery / "manifest.json")
    require(feed["version"] == VERSION and feed["plan_sha256"] == manifest["source_plan"] == PLAN
            and manifest["source_gold"] == GOLD and feed["tools"] == TOOL_NAMES
            and feed["source_databases"] == {k: f["logistics.sqlite"] for k, f in manifest["environments"].items()}
            and check_bundle(base) == SPLITS, "source drift")
    for path, digest in feed["files"].items():
        require(file_digest(delivery / path) == digest, f"changed delivery: {path}")
    stage(base, out, manifest, read(delivery / "dictionary_patch.json"))
    contexts, lineages = set(), set()
    for split, n in SPLITS.items():
        original = pq.read_table(base / f"{split}.parquet")
        by_id = {row["extra_info"]["task_id"]: row for row in original.to_pylist()}
        pairs = public_private(delivery, split)
        require(len(pairs) == n and by_id.keys() == pairs.keys(), "different task sets")
        result = []
        for i, (tid, pair) in enumerate(pairs.items()):
            public, private = pair
            contexts.add(public["actor_context"])
            lineages.add(private["lineage"])
            result.append(convert(by_id[tid], pair, manifest["environments"][private["snapshot"]], i))
        path = out / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(result, schema=original.schema), path)
        require(pq.read_table(path).to_pylist() == result, "parquet round trip")
        write_text(out / f"{split}.prompts.jsonl", "".join(
            dump(dict(task_id=r["extra_info"]["task_id"], prompt=r["prompt"])) + "\n" for r in result))
    require(len(contexts) == 1 and len(lineages) == sum(SPLITS.values()), "prompt variation or overlap")
    manifest.update(contract=NAMED_CONTRACT, parent_sha256=BASE_SHA, delivery_sha256=DELIVERY_SHA,
                    actor_context_sha256=sha(contexts.pop()), dictionary_guided=True,
                    files={p.name: file_digest(p) for p in out.iterdir() if p.is_file()})
    write_text(out / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    require(check_bundle(out) == SPLITS, "output drift")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    require(not out.exists(), "use a fresh output directory")
    for source in (args.base.resolve(), args.delivery.resolve()):
        require(source not in out.parents, "keep the originals immutable")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "bundle"
        staging.mkdir()
        build(args.base.resolve(), args.delivery.resolve(), staging)
        staging.rename(out)
    print(f"Prepared {NAMED_CONTRACT} train=800 validation=200 at {out}")


if __name__ == "__main__":
    main()
