"""Adapt the private fully-async trainer to PI's zero-staleness shared pool."""
from __future__ import annotations

import argparse
from pathlib import Path


# The queue contains complete groups, plus a single None at end of data. A
# queue-length barrier (4) can never admit that sentinel. Let veRL fetch the
# batch or raise TrainingStopException first, leaving final validation awake.
WAIT = "            if self.dynamic_schedule_enabled and ctrl.policy.should_deactivate("
FETCH = "            batch = await self._fit_generate(None)\n"
SKIP = '            self.metrics["training/rollout_window_reset_without_optimizer_step"] = 1.0\n'
CHANGES = (
    (WAIT, "            if self.dynamic_schedule_enabled and not self.only_hybrid and ctrl.policy.should_deactivate("),
    (FETCH, FETCH + '''            if self.only_hybrid:
                # PI_V8_SHARED_BATCH: no further samples can start before reset_staleness.
                if not ctrl.is_hybrid_active:
                    raise RuntimeError("PI shared rollout pool was not activated")
                _allocated_start = time.time()
                await ctrl.deactivate_hybrid_replicas(self.current_param_version)
                self.dynamic_schedule_ctx.last_deactivate_duration_s += time.time() - _allocated_start
'''),
    # A uniform/invalid batch skips the optimizer and normal weight sync. In
    # shared mode those workers have already gone to sleep. Restore the *same*
    # version before exposing the next window, without incrementing Adam.
    (SKIP, SKIP + '''            if self.only_hybrid:
                ctrl = self.dynamic_resource_controller
                await ctrl.sync_hybrid_weights(global_steps=self.current_param_version)
                await ctrl.activate_hybrid_replicas(self.current_param_version)
                self.metrics["training/shared_same_policy_reactivated"] = 1.0
'''),
)


def patched(text: str) -> str:
    if not all(text.count(new) == 1 for _, new in CHANGES):
        if any(new in text for _, new in CHANGES):
            raise ValueError("partial PI shared-pool patch")
        for old, new in CHANGES:
            if text.count(old) != 1:
                raise ValueError(f"unexpected PI trainer near {old.strip()}")
            text = text.replace(old, new, 1)
    if not (text.index(CHANGES[0][1]) < text.index(CHANGES[1][1]) <
            text.index("            batch = self._fit_update_actor(batch)") and
            CHANGES[2][1] + "            return await asyncio.wrap_future(self.rollouter.reset_staleness.remote().future())" in text):
        raise ValueError("unexpected PI shared-pool lifecycle")
    compile(text, "<PI shared trainer>", "exec")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trainer", type=Path)
    path = parser.parse_args().trainer
    old = path.read_text(encoding="utf-8")
    new = patched(old)
    if old != new:
        path.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
