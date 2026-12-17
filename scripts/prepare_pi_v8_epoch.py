"""Prepare run-local guided inputs and validation scheduling for the v8 single-host epoch."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_pi_v8_parallel import EMPTY, classify, kind
from llin_verl.pi_v8_named import NAMED_CONTRACT
from scripts.eval_pi_v8_dictionary import NOTE, variant
from scripts.prepare_pi_v8_grpo import require


def prepare_inputs(bundle, out):
    # The launcher has verified the frozen bundle. Never rewrite it or combine the splits.
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    for split, expected in (("train", 800), ("validation", 200)):
        table = pq.read_table(bundle / f"{split}.parquet")
        require(table.num_rows == expected, f"wrong {split} count")
        rows = table.to_pylist()
        if rows[0]["data_source"] == NAMED_CONTRACT:
            # The named bundle already carries both the dictionary note and the JSON rules.
            require(all(r["data_source"] == NAMED_CONTRACT and r["extra_info"]["split"] == split
                        and r["prompt"][1]["content"].count(NOTE) == 1 for r in rows),
                    "named split or dictionary guidance drift")
        else:
            rows = [variant(row, True, split=split) for row in rows]
        ids = {row["extra_info"]["task_id"] for row in rows}
        require(len(ids) == expected and ids.isdisjoint(seen), "duplicate task or split overlap")
        seen.update(ids)
        path = out / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
        require(pq.read_table(path).to_pylist() == rows, "input round trip changed rows")


def scheduled_source(source):
    """Apply only to a private veRL trainer with parameter sync after each actual update."""
    marker = "# PI_V8_EPOCH_VALIDATION"
    if marker in source:
        return source
    # In this build the terminal call still checks the normal modulo, so it
    # misses a final non-multiple. With sync interval one, weights are current.
    start = "        if self.current_param_version % self.config.trainer.test_freq != 0 or self.local_trigger_step > 1:\n"
    end = "            await self._fit_validate()\n        self._fit_save_checkpoint(force=True)"
    header = "    async def _fit_validate(self, val_before_train=False):\n"
    guard = "        if not need_validate and not val_before_train:\n            return\n"
    for anchor in (start, end, header, guard):
        if source.count(anchor) != 1:
            raise RuntimeError(f"unexpected veRL validation code near {anchor!r}")
    left = source.index(start)
    right = source.index(end) + len(end)
    if not left < right or source[left:right].count("await self._fit_update_weights()") != 1:
        raise RuntimeError("unexpected veRL final sync block")
    source = source[:left] + f"""        {marker}
        await self._fit_validate(final=True)
        self._fit_save_checkpoint(force=True)""" + source[right:]
    source = source.replace(header, header.replace("False):", "False, *, final=False):"))
    # A strict-gate skip can revisit the same version on consecutive batches.
    source = source.replace(guard, """        if not (need_validate or val_before_train or final):
            return
        if getattr(self, "_pi_v8_validated_version", None) == self.current_param_version:
            return
        self._pi_v8_validated_version = self.current_param_version
""")
    compile(source, "<v8 validation schedule>", "exec")
    return source


def validation_rows(fields, truths):
    """Record PI diagnostics alongside validation answers, outside the reward path."""
    rows = []
    for i, truth in enumerate(truths):
        row = {}
        for key in ("trajectory_execution_seconds", "trajectory_generation_seconds",
                    "trajectory_tool_seconds", "trajectory_timeout"):
            if key in fields:
                row[key] = fields[key][i]
        try:
            events = fields["pi_tool_events"][i]
            by_turn = defaultdict(list)
            for event in events:
                by_turn[event["assistant_turn_index"]].append(event)
            turns = [by_turn[t] for t in sorted(by_turn)]
            goal = json.loads(truth["payload_json"])["goal"]
            row.update(
                pi_tool_rounds=len(turns), pi_tool_calls=len(events),
                pi_failed_calls=sum(not e["ok"] for e in events),
                pi_empty_dictionary=sum(
                    e["name"] == "read" and e["ok"] and e["response_sha256"] == EMPTY
                    and e["arguments"].get("path", "").endswith("schema_dictionary.md") for e in events
                ),
                pi_parallel_rounds=sum(len(turn) > 1 for turn in turns),
                pi_query_mode=classify(turns, goal) if kind(goal) in ("dates", "cross") else "not_applicable",
            )
        except (KeyError, IndexError, ValueError, TypeError, AttributeError):
            row["pi_query_mode"] = "unavailable"
        rows.append(row)
    return rows


def validation_source(source):
    """The v8 scorer echoes reward in extra_info. veRL already collected the tensor."""
    marker = "# PI_V8_VALIDATION_SINGLE_REWARD"
    if marker in source:
        return source
    changes = [
        ("        sample_gts = []\n        sample_scores = []\n",
         "        sample_gts = []\n        sample_scores = []\n        pi_rows = []\n"),
        ('''            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
''', f'''            {marker}
            from scripts.prepare_pi_v8_epoch import validation_rows
            pi_rows.extend(validation_rows(test_batch.non_tensor_batch, ground_truths))
            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
                if key == "reward":
                    continue
'''),
        ('''                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
''', '''                reward_extra_infos_dict=dict(reward_extra_infos_dict, **{
                    key: [row.get(key) for row in pi_rows] for key in sorted(set().union(*pi_rows))
                }),
                dump_path=val_data_dir,
'''),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise RuntimeError(f"unexpected veRL validation aggregation near {old!r}")
        source = source.replace(old, new, 1)
    compile(source, "<v8 validation aggregation>", "exec")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trainer", type=Path, required=True)
    args = parser.parse_args()
    source = scheduled_source(args.trainer.read_text(encoding="utf-8"))
    base = args.trainer.parents[2] / "trainer/ppo/ray_trainer.py"
    aggregation = validation_source(base.read_text(encoding="utf-8"))
    prepare_inputs(args.bundle, args.out)
    args.trainer.write_text(source, encoding="utf-8")
    base.write_text(aggregation, encoding="utf-8")
    print("PI v8 guided train=800 validation=200, validate initial, periodic and final policy")


if __name__ == "__main__":
    main()
