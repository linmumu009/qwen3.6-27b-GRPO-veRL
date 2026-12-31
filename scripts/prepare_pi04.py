"""Build PI 04/06 runs from the public inputs, private contracts and independent gold only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llin_verl.pi04_evidence import CONTRACT, CONTRACT06, expected, run_query
from llin_verl.pi_v8_named import NAMED_CONTRACT
from llin_verl.pi_v8_reward import file_digest, sha
from scripts.prepare_pi_v8_grpo import TOOL_NAMES, dump, lines, record, require, write_text

SOURCE06 = "0f255e065440998456c8b5544295d948808c6ea98c6039f315b745c1799acf17"
LOCK06 = "7c615a444d1e7049159cbecc8f8cbf179d71225dc8044e7a58fa89cb019005b0"
SOURCE = "75fbc6716ef300e699b80a1557e80ec6e6b261363fdf39b6c6f92eb4af8d3719"
BASE = "0374ca5b241b12c7d8b7adb37d7852f2b4437ffcd7438b15e1e55d991acfacb4"
OLD_VAL = "8a7b7de987e7d5da184bd447de8af547a4a247885baad86346a98aca253620a9"
SPLITS = {"train": 800, "validation": 200}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def by_id(rows):
    index = {}
    for row in rows:
        tid = row["task_id"]
        require(tid not in index and re.fullmatch(r"PI0[46]N1000T[0-9]{4}", tid), "duplicate or invalid ID")
        index[tid] = row
    return index


def link_databases(out, snapshots, base=None):
    root = out / "sandbox/sft"
    for key in set(snapshots.values()):
        name = Path("sandbox/sft") / key / "logistics.sqlite"
        if base:
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / name, out / name)
    for tid, key in snapshots.items():
        require(re.fullmatch(r"PI0[46]N1000T[0-9]{4}", tid) and re.fullmatch(r"20260628_v2[0-4]", key),
                "invalid pack mapping")
        (root / tid / "documents").mkdir(parents=True, exist_ok=True)
        os.link(root / key / "logistics.sqlite", root / tid / "logistics.sqlite")


def make_row(item, public, fields, gold, files, env, index, contract=CONTRACT):
    user = env["header"] + public["actor_context"] + "\n\n任务：" + public["instruction"]
    goal = item["goal"].copy()
    if contract == CONTRACT06:
        domains = {v[0] for v in goal["cards"]}
        domains.update(goal[k] for k in ("domain", "peer") if k in goal)
        goal["domains"] = sorted(domains)
    row = record(item, user, gold["values"], files, env["system"], "", index, custom_goal=goal)
    extra = row["extra_info"]
    truth = row["reward_model"]["ground_truth"]
    eid = "sft/" + item["task_id"]
    extra["environment_id"] = eid
    for kwargs in extra["tools_kwargs"].values():
        kwargs["create_kwargs"]["environment_id"] = eid
    payload = dump(dict(task_id=item["task_id"], environment_id=eid, split=item["split"],
                        instruction_sha256=sha(user), system_sha256=sha(env["system"]),
                        input_sha256=sha(dump(public)), files=files, evidence=item["evidence"],
                        delivery=fields, goal=goal, gold_sql=gold["sql"],
                        expected=expected(fields["fields"], gold["columns"], gold["values"])))
    row["data_source"] = contract
    truth.update(contract=contract, environment_id=eid, payload_json=payload, payload_sha256=sha(payload))
    return row


def build(bulk, base, out):
    pi = bulk / "pi"
    release = file_digest(pi / "manifest.json")
    new = release == SOURCE06
    contract = CONTRACT06 if new else CONTRACT
    require(release in (SOURCE, SOURCE06) and file_digest(base / "manifest.json") == BASE,
            "unrecognized release")
    src, old = read(pi / "manifest.json"), read(base / "manifest.json")
    if new:
        require(src["version"] == CONTRACT06 and src["validation_id"] == "06", "06 drift")
    else:
        require(src["validation01"] == old["delivery_sha256"] and old["contract"] == NAMED_CONTRACT, "01 drift")
    for name in ("train.jsonl", "validation.jsonl", "private/train.jsonl", "private/validation.jsonl",
                 "submission.json", "environment.json"):
        require(file_digest(pi / name) == src["files"][name], name)
    lock = read(bulk / "lock.json")
    require(file_digest(bulk / "lock.json") == (LOCK06 if new else src["lock_sha256"])
            and file_digest(bulk / "plan.json") == (lock["files"]["plan.json"] if new else lock["plan"])
            and file_digest(bulk / "gold.private.jsonl") == src["gold_sha256"], "plan or gold changed")
    env = read(pi / "environment.json")
    items = by_id(read(bulk / "plan.json")["items"])
    golds = by_id(lines(bulk / "gold.private.jsonl"))
    require(items.keys() == golds.keys() == env["packs"].keys() and len(items) == 1000, "incomplete inputs")
    for name in ("pi_tool_schema.json", "pi_workspace_tools.yaml", "validation.parquet"):
        require(file_digest(base / name) == old["files"][name], "01 changed")
        if new and name == "validation.parquet":
            continue
        shutil.copyfile(base / name, out / ("validation01.parquet" if name == "validation.parquet" else name))
    legacy = pq.read_table(base / "validation.parquet")
    require(env["system"] == legacy.to_pylist()[0]["prompt"][0]["content"]
            and env["tools"] == read(out / "pi_tool_schema.json"), "SFT protocol mismatch")
    environments = old["environments"]
    if new:
        environments = {k: {"logistics.sqlite": v["logistics.sqlite"]} for k, v in environments.items()}
    for key, mapping in environments.items():
        require(mapping["logistics.sqlite"] == src["source_databases"][key] == env["databases"][key],
                "different snapshot")
        for name in mapping:
            rel = Path("sandbox/sft") / key / name
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / rel, out / rel)
    lineages, snapshots = set(), {}
    for split, count in SPLITS.items():
        result = []
        for i, (public, meta) in enumerate(zip(lines(pi / f"{split}.jsonl"),
                                               lines(pi / "private" / f"{split}.jsonl"), strict=True)):
            tid = meta["task_id"]
            item, pack, gold = items[tid], env["packs"][tid], golds[tid]
            require(meta["split"] == item["split"] == split and meta["lineage"] not in lineages
                    and meta["lineage"] == item["lineage"] and meta["contract"] == item["contract"]
                    and meta["snapshot"] == item["db"] and tid not in snapshots
                    and meta["database_sha256"] == env["databases"][item["db"]]
                    and meta["evidence"] == item["evidence"] and pack.keys() == item["evidence"].keys()
                    and set(public) == {"actor_context", "instruction"} and sha(dump(public)) == meta["input_sha256"]
                    and sha(dump(pack)) == meta["documents_sha256"], f"binding mismatch {tid}")
            snapshots[tid] = item["db"]
            lineages.add(meta["lineage"])
            folder = out / "sandbox/sft" / tid
            (folder / "documents").mkdir(parents=True)
            files = {"logistics.sqlite": meta["database_sha256"]}
            for name, text in pack.items():
                require(re.fullmatch(r"(schema_dictionary|documents/\w+)\.md", name), "invalid pack path")
                parents = item["evidence"][name]
                require(all(name in pack[v] for v in parents), "attachment drift")
                write_text(folder / name, text)
                files[name] = sha(text)
            if gold["sql"]:
                _, rows = run_query(folder.parent / item["db"] / "logistics.sqlite", (gold["sql"], set(), "|"))
                if new and rows == [(None,)] and meta["contract"].get("legacy_missing"):
                    rows = [("缺数据",)]
                require(rows == [tuple(gold["values"])], f"gold SQL drift {tid}")
            result.append(make_row(item, public, meta["contract"], gold, files, env, i, contract))
        require(len(result) == count, "split size")
        table = pa.Table.from_pylist(result, schema=legacy.schema)
        path = out / (("validation06.parquet" if new else "validation04.parquet") if split == "validation" else "train.parquet")
        pq.write_table(table, path)
        require(pq.read_table(path).to_pylist() == result, "round trip")
    link_databases(out, snapshots)
    manifest = dict(contract=contract, release=release, baseline=BASE, snapshots=snapshots,
                    environments=environments, counts=SPLITS, frozen01=None if new else OLD_VAL,
                    files={f.name: file_digest(f) for f in out.iterdir() if f.is_file()})
    write_text(out / "manifest.json", dump(manifest) + "\n")
    check(out)


def check(bundle):
    m = read(bundle / "manifest.json")
    new = m["contract"] == CONTRACT06
    require(m["baseline"] == BASE and m["counts"] == SPLITS, "release drift")
    if new:
        require(m["release"] == SOURCE06 and set(bundle.glob("validation*.parquet")) == {bundle / "validation06.parquet"},
                "06 requires isolated validation")
    else:
        require(m["contract"] == CONTRACT and m["release"] == SOURCE and m["files"]["validation01.parquet"] == OLD_VAL,
                "04 release drift")
    for name, digest in m["files"].items():
        require(file_digest(bundle / name) == digest, f"changed {name}")
    root = bundle / "sandbox/sft"
    for key, files in m["environments"].items():
        for name, digest in files.items():
            require(file_digest(root / key / name) == digest, "01 sandbox drift")
    seen = set()
    for split, count in SPLITS.items():
        rows = pq.read_table(bundle / (("validation06.parquet" if new else "validation04.parquet") if split == "validation" else "train.parquet")).to_pylist()
        require(len(rows) == count, "wrong split size")
        for row in rows:
            extra, truth = row["extra_info"], row["reward_model"]["ground_truth"]
            task = json.loads(truth["payload_json"])
            tid = task["task_id"]
            eid, folder = "sft/" + tid, root / tid
            require(tid not in seen and tid == extra["task_id"] == truth["task_id"]
                    and row["data_source"] == truth["contract"] == m["contract"]
                    and tid.startswith("PI06N" if new else "PI04N")
                    and split == extra["split"] == task["split"]
                    and task["environment_id"] == extra["environment_id"] == truth["environment_id"] == eid
                    and sha(truth["payload_json"]) == truth["payload_sha256"]
                    and sha(row["prompt"][0]["content"]) == task["system_sha256"]
                    and sha(row["prompt"][1]["content"]) == task["instruction_sha256"] == extra["instruction_sha256"]
                    and row["agent_name"] == "pi_agent" and extra["tool_selection"] == TOOL_NAMES
                    and extra["tools_kwargs"] == {k: {"create_kwargs": {"environment_id": eid}} for k in TOOL_NAMES},
                    "row or environment drift")
            seen.add(tid)
            actual = {f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file()}
            require(actual == task["files"].keys() == set(task["evidence"]) | {"logistics.sqlite"}
                    and (folder / "logistics.sqlite").samefile(root / m["snapshots"][tid] / "logistics.sqlite")
                    and task["files"]["logistics.sqlite"] == m["environments"][m["snapshots"][tid]]["logistics.sqlite"]
                    and all(not (folder / name).is_symlink() and file_digest(folder / name) == task["files"][name]
                            for name in task["evidence"]), f"pack drift {tid}")
    require(seen == m["snapshots"].keys(), "pack index")
    return m["counts"]


def prepare_dual(bundle, out):
    """Never put 01 training rows or either held-out set into the training sampler."""
    train = pq.read_table(bundle / "train.parquet")
    groups = {}
    seen = {r["task_id"] for r in train["extra_info"].to_pylist()}
    require(len(seen) == train.num_rows == 800, "train cardinality")
    heldout = []
    labels = (("06", CONTRACT06),) if (bundle / "validation06.parquet").exists() else (("04", CONTRACT), ("01", NAMED_CONTRACT))
    for label, contract in labels:
        table = pq.read_table(bundle / f"validation{label}.parquet")
        ids = {}
        for row in table.to_pylist():
            truth = row["reward_model"]["ground_truth"]
            key = truth["task_id"]
            require(key not in seen and truth["contract"] == row["data_source"] == contract
                    and row["extra_info"]["split"] == "validation", "validation leakage")
            ids[key] = [contract, truth["payload_sha256"]]
            seen.add(key)
        require(len(ids) == 200, "validation size")
        groups[label] = ids
        heldout.append(table)
    shutil.copyfile(bundle / "train.parquet", out / "train.parquet")
    pq.write_table(pa.concat_tables(heldout), out / "validation.parquet")
    write_text(out / "validation_groups.json", dump(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bulk", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--restore-db", action="store_true", help="Relink local DBs after a DB-free transfer")
    args = parser.parse_args()
    dest = args.output.resolve()
    if args.restore_db:
        require(file_digest(args.base / "manifest.json") == BASE or read(args.base / "manifest.json").get("release") == SOURCE, "unrecognized database source")
        link_databases(dest, read(dest / "manifest.json")["snapshots"], args.base)
        check(dest)
    else:
        require(not dest.exists(), "fresh output required")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "bundle"
            stage.mkdir()
            build(args.bulk, args.base, stage)
            stage.rename(dest)
    print(read(dest / "manifest.json")["contract"], "verified", SPLITS)
