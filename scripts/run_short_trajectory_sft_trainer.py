"""Respect the CPU pinning config in the pinned MindSpeed optimizer."""

from __future__ import annotations

import inspect
import textwrap


def honor_pageable_cpu_offload() -> None:
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    method = HybridDeviceOptimizer._get_sub_optimizer_param_groups
    source = textwrap.dedent(inspect.getsource(method))
    unconditional = "param = param.detach().clone().cpu().pin_memory()"
    if unconditional not in source:
        return
    if source.count(unconditional) != 1:
        raise RuntimeError("unexpected CPU optimizer implementation")
    line = next(line for line in source.splitlines() if unconditional in line)
    indent = line[: len(line) - len(line.lstrip())]
    configurable = (
        "param = param.detach().clone().cpu()\n"
        f"{indent}if self.pin_cpu_params:\n"
        f"{indent}    param = param.pin_memory()"
    )
    scope: dict = {}
    patched = compile(source.replace(unconditional, configurable), inspect.getfile(method), "exec")
    exec(patched, method.__globals__, scope)
    HybridDeviceOptimizer._get_sub_optimizer_param_groups = scope[method.__name__]


if __name__ == "__main__":
    from verl.trainer import sft_trainer

    honor_pageable_cpu_offload()
    sft_trainer.main()
