"""CPU checks against the actual PI 06 image, tokenizer and parent before allocating NPUs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from scripts.prepare_pi_v8_epoch import check_resume, parent_source, prepare_inputs
from scripts.prepare_pi_v8_grpo import require


def main():
    check_resume(Path("/parent/global_step_50"))
    parent_source(Path("/source/verl/experimental/fully_async_policy/fully_async_trainer.py").read_text())
    bundle = Path("/bundle")
    tok = AutoTokenizer.from_pretrained("/model", local_files_only=True)
    tools = json.loads((bundle / "pi_tool_schema.json").read_text())
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "inputs"
        prepare_inputs(bundle, dest)
        require(set(json.loads((dest / "validation_groups.json").read_text())) == {"06"}, "validation drift")
        for name, count in (("train", 800), ("validation", 200)):
            rows = pq.read_table(dest / f"{name}.parquet").to_pylist()
            lengths = [len(tok.apply_chat_template(r["prompt"], tools=tools, tokenize=True,
                                                   add_generation_prompt=True, return_dict=False)) for r in rows]
            require(len(rows) == count and 100 < min(lengths) <= max(lengths) <= 4096, "prompt length")
            print(name, count, min(lengths), max(lengths), flush=True)


if __name__ == "__main__":
    main()
