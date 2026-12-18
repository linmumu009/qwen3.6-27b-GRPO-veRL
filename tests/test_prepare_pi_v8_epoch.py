import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS

import pytest

from scripts.eval_pi_v8_dictionary import NOTE, dump, sha, variant
from scripts.pi_v8_calibration import MAX_PARALLEL_CALLS
from scripts.prepare_pi_v8_epoch import scheduled_source, synchronous_validation_source, validation_rows, validation_source


TRAINER = """\
class Trainer:
    async def fit(self):
        if self.current_param_version % self.config.trainer.test_freq != 0 or self.local_trigger_step > 1:
            await self._fit_update_weights()
            await self._fit_validate()
        self._fit_save_checkpoint(force=True)

    async def _fit_validate(self, val_before_train=False):
        if self.local_trigger_step != 1:
            return
        need_validate = self.current_param_version > 0 and self.current_param_version % self.config.trainer.test_freq == 0
        if not need_validate and not val_before_train:
            return
        self.validated.append(self.current_param_version)
"""


@pytest.mark.parametrize("end", [0, 8, 10, 25, 197, 200])
def test_validate_actual_version_only_once_and_at_finish(end):
    text = scheduled_source(TRAINER)
    assert scheduled_source(text) == text
    ns = {}
    exec(text, ns)
    trainer = ns["Trainer"]()
    trainer.config = NS(trainer=NS(test_freq=10))
    trainer.validated = []
    trainer.local_trigger_step = 1
    trainer.current_param_version = 0
    saved = []
    trainer._fit_save_checkpoint = lambda force: saved.append(force)

    async def run():
        await trainer._fit_validate(True)
        for version in range(end + 1):
            trainer.current_param_version = version
            await trainer._fit_validate()
            await trainer._fit_validate()  # consecutive batches with no optimizer update
        await trainer.fit()

    asyncio.run(run())
    assert trainer.validated == sorted({*range(0, end + 1, 10), end})
    assert saved == [True]


def test_reject_trainer_drift():
    with pytest.raises(RuntimeError):
        scheduled_source(TRAINER.replace("await self._fit_update_weights()", "pass"))


VALIDATION = """\
class Validator:
    def validate(self, batches):
        sample_gts = []
        sample_scores = []
        reward_extra_infos_dict = defaultdict(list)
        for scores, reward_extra_info, test_batch, ground_truths in batches:
            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
                reward_extra_infos_dict[key].extend(values)
        val_data_dir = "validation"
        self.dump(
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
        )
        return reward_extra_infos_dict
"""


def test_validation_records_one_reward_per_question_and_separate_diagnostics():
    from collections import defaultdict

    text = validation_source(VALIDATION)
    assert validation_source(text) == text
    with pytest.raises(RuntimeError, match="aggregation"):
        validation_source(VALIDATION.replace("sample_gts", "labels"))
    env = {"defaultdict": defaultdict}
    exec(text, env)
    validator = env["Validator"]()
    dumped = {}
    validator.dump = lambda **kwargs: dumped.update(kwargs["reward_extra_infos_dict"])
    batches = []
    for size in [16] * 12 + [8]:
        scores = [0, 1] * (size // 2)
        extras = dict(reward=list(scores), acc=list(scores))
        batch = NS(non_tensor_batch={"trajectory_execution_seconds": [3.2] * size})
        batches.append((scores, extras, batch, [{}] * size))
    fields = validator.validate(batches)
    assert fields == dict(reward=[0, 1] * 100, acc=[0, 1] * 100)
    assert dumped["trajectory_execution_seconds"] == [3.2] * 200
    assert dumped["pi_query_mode"] == ["unavailable"] * 200


WRITER = """\
class Validator:
    global_steps = 60

    def validate(self, val_data_dir):
        if val_data_dir:
            self._dump_generations(
                dump_path=val_data_dir,
            )

    def train(self):
        self._dump_generations(dump_path="rollout")
"""


def test_validation_finishes_file_before_selection(tmp_path):
    text = synchronous_validation_source(WRITER)
    assert synchronous_validation_source(text) == text
    ns = {}
    exec(text, ns)
    validator = ns["Validator"]()
    partial, release = Event(), Event()

    def write(dump_path, global_steps):
        with (dump_path / f"{global_steps}.jsonl").open("w") as stream:
            stream.write("{}\n" * 34)
            stream.flush()
            partial.set()
            assert release.wait(5)
            stream.write("{}\n" * 166)

    validator._write_generations = write
    queued = []
    validator._dump_generations = lambda dump_path: queued.append(dump_path)
    validator.train()
    assert queued == ["rollout"]
    path = tmp_path / "60.jsonl"
    with ThreadPoolExecutor(max_workers=1) as pool:
        validation = pool.submit(validator.validate, tmp_path)
        try:
            assert partial.wait(5)
            assert len(path.read_text().splitlines()) == 34
            assert not validation.done()
        finally:
            release.set()
        validation.result(timeout=5)
    assert len(path.read_text().splitlines()) == 200
    assert queued == ["rollout"]


def test_validation_write_error_propagates_and_drift_fails_closed():
    def failed_write(**kwargs):
        raise OSError("disk full")

    ns = {}
    exec(synchronous_validation_source(WRITER), ns)
    validator = ns["Validator"]()
    validator._write_generations = failed_write
    with pytest.raises(OSError, match="disk full"):
        validator.validate("validation")
    with pytest.raises(RuntimeError, match="validation writer"):
        synchronous_validation_source(WRITER.replace("dump_path=val_data_dir", "dump_path=folder"))


def test_validation_parallel_query_summary_does_not_dump_raw_events():
    from scripts.audit_pi_v8_parallel import EMPTY

    truth = dict(payload_json=json.dumps(dict(goal=dict(op="stats", domains=["揽收", "派送"]))))
    events = [dict(name="read", ok=True, arguments={"path": "/workspace/schema_dictionary.md"},
                   response_sha256=EMPTY, assistant_turn_index=1)]
    for table in ("fact_pickup", "fact_delivery"):
        events.append(dict(name="bash", ok=True, arguments={"command": f"SELECT COUNT(*) FROM {table}"},
                           assistant_turn_index=2))
    row, = validation_rows({"pi_tool_events": [events]}, [truth])
    assert row == dict(pi_tool_rounds=2, pi_tool_calls=3, pi_failed_calls=0, pi_empty_dictionary=1,
                       pi_parallel_rounds=1, pi_query_mode="parallel")


def test_guided_validation_keeps_its_split_and_scoring_target():
    text = "布局\n- 数据字典：/workspace/schema_dictionary.md\n\n任务：查记录数"
    meta = dict(task_id="held_out", split="validation", instruction_sha256=sha(text))
    body = dict(task_id="held_out", instruction_sha256=sha(text), goal={"op": "stats"}, expected=[8])
    payload = dump(body)
    truth = dict(task_id="held_out", payload_json=payload, payload_sha256=sha(payload))
    row = dict(extra_info=meta, reward_model=dict(ground_truth=truth),
               prompt=[dict(role="system", content="PI"), dict(role="user", content=text)])
    with pytest.raises(ValueError):
        variant(row, True)
    guided = variant(row, True, split="validation")
    user = guided["prompt"][1]["content"]
    assert user.replace(NOTE, "") == text and user.count(NOTE) == 1
    assert guided["extra_info"] == dict(meta, instruction_sha256=sha(user))
    gt = guided["reward_model"]["ground_truth"]
    assert json.loads(gt["payload_json"]) == dict(body, instruction_sha256=sha(user))
    assert gt["payload_sha256"] == sha(gt["payload_json"])


def test_single_host_full_profile():
    root = Path(__file__).resolve().parents[1] / "scripts"
    host = (root / "run_pi_v8_grpo_single_host.sh").read_text(encoding="utf-8")
    run = (root / "run_pi_v8_grpo.sh").read_text(encoding="utf-8")
    assert "1:--full) export PI_V8_FULL_EPOCH=1 TOTAL_TRAINING_STEPS=200" in host
    assert "trainer.val_before_train=true trainer.test_freq=10" in run
    assert "data.val_max_samples=-1" in run and "rollout.val_kwargs.n=1" in run
    assert 'data.val_files="$val_file"' in run and '"${validation[@]}"' in run
    assert MAX_PARALLEL_CALLS == 15
    assert f"export MAX_PARALLEL_TOOL_CALLS={MAX_PARALLEL_CALLS} " in run
    launcher = (root / "run_pi_grpo_fully_async_tp4_pp2_cp2.sh").read_text(encoding="utf-8")
    assert 'actor_rollout_ref.rollout.multi_turn.max_parallel_calls="${MAX_PARALLEL_TOOL_CALLS}"' in launcher
    assert "RESPONSES_PER_GROUP=8 GROUPS_PER_STEP=4" in run
