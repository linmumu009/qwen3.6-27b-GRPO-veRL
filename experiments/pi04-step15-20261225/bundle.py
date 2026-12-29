"""Pack or restore the synthetic PI04 dataset. Use from a checkout of the project."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.prepare_pi04 import check, link_databases, prepare_dual  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def catalog(root, destination):
    for split in ("train", "validation04", "validation01"):
        rows = pq.read_table(root / f"{split}.parquet").to_pylist()
        with (destination / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["task_id", "row_index", "op", "task_section", "expected",
                          "fields", "gold_sql", "instruction_sha256", "payload_sha256"])
            for i, row in enumerate(rows):
                truth = row["reward_model"]["ground_truth"]
                task = json.loads(truth["payload_json"])
                question = row["prompt"][-1]["content"].rsplit("任务：", 1)[-1]
                out.writerow([truth["task_id"], i, task["goal"]["op"], question,
                              json.dumps(task["expected"], ensure_ascii=False),
                              json.dumps(task["delivery"]["fields"], ensure_ascii=False),
                              task.get("gold_sql"), task["instruction_sha256"], truth["payload_sha256"]])


def pack(source):
    check(source)
    dest = HERE / "inputs"
    dest.mkdir(exist_ok=True)
    m = json.loads((source / "manifest.json").read_bytes())
    for name in ["manifest.json", *m["files"]]:
        shutil.copyfile(source / name, dest / name)
    root = source / "sandbox/sft"
    # Include all original markdown, and the SQLite file once per snapshot.
    paths = list(root.rglob("*.md")) + [root / key / "logistics.sqlite" for key in m["environments"]]
    with ZipFile(dest / "sandbox.zip", "w") as archive:
        for path in sorted(paths, key=lambda p: p.as_posix()):
            data = path.read_bytes()
            if path.is_symlink() or not data:
                raise ValueError(path)
            info = ZipInfo(path.relative_to(source).as_posix())
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    catalog(source, dest)
    print(f"Packed {len(paths)} files")


def restore(target):
    source = HERE / "inputs"
    m = json.loads((source / "manifest.json").read_bytes())
    if sha(source / "manifest.json") != "16060f8534441483f6a480bbb8a88dcb9da6132af88aa57638ad85f4d06c4996":
        raise ValueError("unexpected PI04 release")
    target.mkdir(parents=True, exist_ok=False)
    bundle = target / "bundle"
    bundle.mkdir()
    for name in ["manifest.json", *m["files"]]:
        if name in m["files"] and sha(source / name) != m["files"][name]:
            raise ValueError(name)
        shutil.copyfile(source / name, bundle / name)
    expected = {f"sandbox/sft/{key}/{name}": digest
                for key, files in m["environments"].items() for name, digest in files.items()}
    for name in ("train", "validation04"):
        for row in pq.read_table(bundle / (name + ".parquet")).to_pylist():
            task = json.loads(row["reward_model"]["ground_truth"]["payload_json"])
            for f in task["evidence"]:
                expected[f"sandbox/{task['environment_id']}/{f}"] = task["files"][f]
    with ZipFile(source / "sandbox.zip") as archive:
        if set(archive.namelist()) != set(expected) or len(archive.namelist()) != len(expected):
            raise ValueError("unexpected sandbox members")
        for name, digest in expected.items():
            path = (bundle / name).resolve()
            if not path.is_relative_to(bundle.resolve()):
                raise ValueError(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
            if sha(path) != digest:
                raise ValueError(name)
    link_databases(bundle, m["snapshots"])
    print("Restored", check(bundle))
    dual = target / "inputs"
    dual.mkdir()
    prepare_dual(bundle, dual)
    # Writer versions can produce different Parquet bytes for identical Arrow rows.
    # Keep the exact training-time serialization after checking semantic equivalence.
    val = "validation.parquet"
    groups = "validation_groups.json"
    runtime = source / "runtime"
    if (pq.read_table(dual / val).to_pylist() != pq.read_table(runtime / val).to_pylist()
            or json.loads((dual / groups).read_bytes()) != json.loads((runtime / groups).read_bytes())):
        raise ValueError("combined validation split drift")
    for filename in (val, groups):
        shutil.copyfile(runtime / filename, dual / filename)
    print("04 + 01 validation", pq.read_table(dual / val).num_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pack", "restore"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    (pack if args.mode == "pack" else restore)(args.path)
