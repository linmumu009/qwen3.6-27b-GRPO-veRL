"""Prepare run-local guided inputs and validation scheduling for the v8 single-host epoch."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_pi_v8_dictionary import variant
from scripts.prepare_pi_v8_grpo import require


def prepare_inputs(bundle, out):
    # The launcher has verified the frozen bundle. Never rewrite it or combine the splits.
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    for split, expected in (("train", 800), ("validation", 200)):
        table = pq.read_table(bundle / f"{split}.parquet")
        require(table.num_rows == expected, f"wrong {split} count")
        rows = [variant(row, True, split=split) for row in table.to_pylist()]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trainer", type=Path, required=True)
    args = parser.parse_args()
    source = scheduled_source(args.trainer.read_text(encoding="utf-8"))
    prepare_inputs(args.bundle, args.out)
    args.trainer.write_text(source, encoding="utf-8")
    print("PI v8 guided train=800 validation=200, validate initial, periodic and final policy")


if __name__ == "__main__":
    main()
