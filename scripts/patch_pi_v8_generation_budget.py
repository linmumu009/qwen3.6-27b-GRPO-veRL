"""Install PI training-only hooks on the private veRL copy after other launch patches."""
from __future__ import annotations

import argparse
from pathlib import Path


SERVER = "workers/rollout/vllm_rollout/vllm_async_server.py"
CLIENT = "workers/rollout/llm_server.py"
TOOL = "experimental/agent_loop/tool_agent_loop.py"
TRAINER = "experimental/separation/ray_trainer.py"


def patched(name, source):
    raw = "        finish_reason = final_res.outputs[0].finish_reason\n"
    partial = "            final_output.stop_reason = output.stop_reason\n"
    before = "        # first time to set num_preempted\n"
    merged = "        # Check termination conditions\n"
    empty = "        response_ids = agent_data.prompt_ids[-len(agent_data.response_mask) :]\n"
    audit = "        reward_extra_infos_dict = dict(self.reward_extra_infos_dict)\n"
    changes = {
        SERVER: [(raw, raw + '        extra_fields["pi_raw_finish"] = finish_reason\n')],
        CLIENT: [(partial, partial + '''            # Keep the actual reason even when the client rewrites stop_reason.
            final_output.extra_fields["pi_raw_finish"] = output.extra_fields.get("pi_raw_finish")
            if output.stop_reason in ("abort", "aborted"):
                final_output.extra_fields["pi_interrupted"] = True
''')],
        TOOL: [
            (before, '''        pi_budget = getattr(agent_data, "_pi_budget", None)
        if pi_budget is not None and not pi_budget.observe(output):
            return AgentState.TERMINATED
''' + before),
            (merged, '''        # Retain the decoded actions but never parse/execute a truncated call.
        if pi_budget is not None and pi_budget.finish == "length":
            return AgentState.TERMINATED
''' + merged),
            (empty, empty.rstrip() + " if agent_data.response_mask else []\n"),
        ],
        TRAINER: [(audit, audit + '''        for key in ("trajectory_timeout", "pi_v8_budget_limit", "pi_v8_budget_hit",
                    "pi_v8_generated", "pi_v8_final_turn", "pi_v8_finish",
                    "pi_v8_behavior_valid", "pi_v8_behavior_version"):
            if key in batch.non_tensor_batch:
                reward_extra_infos_dict[key] = batch.non_tensor_batch[key].tolist()
''')],
    }
    applied = changes[name][0][1] in source
    for old, new in changes[name]:
        if source.count(new if applied else old) != 1:
            raise RuntimeError(f"unexpected PI budget patch source in {name}: {old!r}")
        if not applied:
            source = source.replace(old, new, 1)
    compile(source, name, "exec")
    return source


def install(root):
    updates = {}
    for name in (SERVER, CLIENT, TOOL, TRAINER):
        path = root / name
        text = path.read_text(encoding="utf-8")
        new = patched(name, text)
        if new != text:
            updates[path] = new
    for path, text in updates.items():
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    install(parser.parse_args().root)
