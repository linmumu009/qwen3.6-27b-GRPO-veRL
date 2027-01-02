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


def isolate_validation(text: str) -> str:
    """On a zero-staleness PI run, keep the four-group window full until selection."""
    # Weight sync/reactivation must precede validation. The rollouter monitor
    # cannot admit another group while staleness_samples == max_required_samples.
    # Keep reset outside the step timer so validation does not enter actor time.
    reset = "        timing_raw = await asyncio.wrap_future(self.rollouter.reset_staleness.remote().future())\n"
    validate = "        await self._fit_validate()\n        self._fit_save_checkpoint()\n"
    hold = '''        freq = self.config.trainer.test_freq
        if (self.only_hybrid and self.current_param_version > 0 and freq > 0
                and self.current_param_version % freq == 0
                and getattr(self, "_pi_v8_validated_version", None) != self.current_param_version):
            if self.staleness_threshold != 0 or self.local_trigger_step != 1:
                raise RuntimeError("PI validation isolation requires a closed single-version window")
            self._pi_held_version = self.current_param_version
            print("[PI_WINDOW_HOLD]", self.current_param_version, time.time_ns(), flush=True)
            timing_raw = {"training/validation_window_held": 1.0}
        else:
            timing_raw = await asyncio.wrap_future(self.rollouter.reset_staleness.remote().future())
'''
    release = '''        await self._fit_validate()
        held = getattr(self, "_pi_held_version", None)
        if held is not None:
            if held != self.current_param_version or getattr(self, "_pi_v8_validated_version", None) != held:
                raise RuntimeError("PI validation did not complete for the synchronized version")
            print("[PI_WINDOW_RELEASE]", held, time.time_ns(), flush=True)
            rollout_reset_timing_raw = await asyncio.wrap_future(self.rollouter.reset_staleness.remote().future())
            self._pi_held_version = None
            self.logger.log(data=rollout_reset_timing_raw, step=held)
        self._fit_save_checkpoint()
'''
    if "_pi_v8_validated_version" not in text or "PI_V8_SHARED_BATCH" not in text:
        raise ValueError("PI validation isolation requires the epoch and shared-pool hooks")
    if "[PI_WINDOW_" in text:
        if text.count(hold) != 1 or text.count(release) != 1:
            raise ValueError("partial PI validation window patch")
        return text
    if text.count(reset) != 1 or text.count(validate) != 1:
        raise ValueError("unexpected PI validation window lifecycle")
    if not (text.index("rollout_reset_timing_raw = await self._fit_update_weights()")
            < text.index(validate) < text.index("async def _fit_update_weights(")
            < text.index(reset) < text.index("async def _fit_validate(")):
        raise ValueError("unexpected PI validation or weight synchronization order")
    text = text.replace(reset, hold).replace(validate, release)
    compile(text, "<PI validation window>", "exec")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trainer", type=Path)
    parser.add_argument("--isolate-validation", action="store_true")
    args = parser.parse_args()
    path = args.trainer
    old = path.read_text(encoding="utf-8")
    new = patched(old)
    if args.isolate_validation:
        new = isolate_validation(new)
    if old != new:
        path.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
