#!/usr/bin/env python3
"""Keep HF initialization when dist-checkpoint saving has no load path."""

from __future__ import annotations

import argparse
from pathlib import Path


MARKER = "LLIN_DIST_CHECKPOINT_INIT_FALLBACK"

OLD = """\
        if self.engine_config.use_dist_checkpointing:
            load_mcore_dist_weights(
                module, self.engine_config.dist_checkpointing_path, is_value_model=self.is_value_model
            )
        else:
"""

NEW = """\
        # LLIN_DIST_CHECKPOINT_INIT_FALLBACK: use_dist_checkpointing selects
        # the model save format too. A fresh run has no dist checkpoint path,
        # so initialize from the configured HF model and still save Megatron
        # shards later. A real resume path continues to load dist weights.
        if self.engine_config.use_dist_checkpointing and self.engine_config.dist_checkpointing_path:
            load_mcore_dist_weights(
                module, self.engine_config.dist_checkpointing_path, is_value_model=self.is_value_model
            )
        else:
"""


def patch(target: Path) -> str:
    source = target.read_text(encoding="utf-8")
    if MARKER in source:
        return "already-patched"
    if OLD not in source:
        raise RuntimeError(f"Refusing to patch unexpected veRL source: {target}")
    target.write_text(source.replace(OLD, NEW, 1), encoding="utf-8")
    return "patched"


def patch_pageable_optimizer(target: Path) -> str:
    """Install the SFT CPU pinning fix in each Ray actor before optimizer creation."""
    source = target.read_text(encoding="utf-8")
    anchor = "        self.optimizer = self._build_optimizer()\n"
    replacement = (
        "        from scripts.run_short_trajectory_sft_trainer import honor_pageable_cpu_offload\n"
        "        honor_pageable_cpu_offload()\n" + anchor
    )
    if replacement in source:
        return "already-patched"
    if source.count(anchor) != 1:
        raise RuntimeError(f"Expected one Megatron optimizer initialization in {target}")
    updated = source.replace(anchor, replacement)
    compile(updated, str(target), "exec")
    target.write_text(updated, encoding="utf-8")
    return "patched"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("/verl/verl/workers/engine/megatron/transformer_impl.py"),
    )
    parser.add_argument("--pageable-optimizer", action="store_true")
    args = parser.parse_args()
    print(f"{patch(args.target)}: {args.target}")
    if args.pageable_optimizer:
        print(f"pageable optimizer {patch_pageable_optimizer(args.target)}: {args.target}")


if __name__ == "__main__":
    main()
