"""No accelerator or production checkpoint is needed for this selection simulation."""
import asyncio
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from llin_verl.pi_v8_checkpoints import publish, select, selected_contents, validation_summary, verify_checkpoint
from scripts.prepare_pi_v8_epoch import check_resume, check_selection_storage, selection_engine, selection_source


def test_resume_engine_targets_the_load_call_only():
    from scripts.prepare_pi_v8_epoch import resume_engine
    source = """class Engine:
    def load_checkpoint(self, local_path, hdfs_path, del_local_after_load):
        self.checkpoint_mananager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )
"""
    patched = resume_engine(source)
    assert patched == resume_engine(patched)
    assert patched.count("with resume_cpu_adam(") == 1
    with pytest.raises(RuntimeError, match="reader"):
        resume_engine(source.replace("mananager", "manager"))


def test_resume_cpu_adam_preserves_slots_and_next_update():
    from copy import deepcopy
    from llin_verl.pi_v8_checkpoints import _reuse_cpu_adam_slots
    torch = pytest.importorskip("torch")
    param = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.AdamW([param], lr=0.001)
    opt.param_update_in_fp32 = True
    opt.gpu_optimizer = None
    opt.offload_fraction = 1
    opt.param_to_inner_param = {param: param.detach()}
    opt._sync_hdo_param_groups_to_sub_optimizers = lambda: None
    param.grad = torch.ones(3)
    opt.step()
    state = opt.state[param]
    state["master_param"] = opt.param_to_inner_param[param]
    with _reuse_cpu_adam_slots(opt, 50):
        opt.load_state_dict(opt.state_dict())
        loaded = opt.state_dict()
        loaded["param_groups"][0]["step"] = 50
        opt.load_state_dict(loaded)
        # Simulate the separate DCP parameter shard copy.
        state["exp_avg"].fill_(0.4)
        state["exp_avg_sq"].fill_(0.3)
        state["step"].fill_(1)
    assert opt.state[param] is state and state["step"].item() == 50
    assert "load_state_dict" not in vars(opt)
    target = torch.nn.Parameter(param.detach().clone())
    reference = torch.optim.AdamW([target], lr=0.001)
    reference.load_state_dict(deepcopy(opt.state_dict()))
    target.grad = param.grad.clone()
    opt.step()
    reference.step()
    assert torch.equal(target, param) and state["step"].item() == 51
    with pytest.raises(ValueError, match="new tensors"):
        with _reuse_cpu_adam_slots(opt, 50):
            opt.load_state_dict(deepcopy(opt.state_dict()))
    with pytest.raises(ValueError, match="do not match"):
        with _reuse_cpu_adam_slots(opt, 60):
            opt.load_state_dict(opt.state_dict())
    assert "load_state_dict" not in vars(opt)


def record(step, correct):
    return dict(step=step, correct=correct, total=200, dataset="frozen")


def write_validation(folder, step, correct):
    folder.mkdir(exist_ok=True)
    p = folder / f"{step}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for i in reversed(range(200)):
            truth = dict(task_id=str(i), contract="named", payload_sha256=str(i))
            row = dict(step=step, gts=truth if i % 2 else json.dumps(truth),
                       reward_contract="named", score=float(i < correct),
                       judge_state="PASS" if i < correct else ("FAIL" if i % 2 else "UNKNOWN"))
            print(json.dumps(row), file=f)
    return p


@dataclass(frozen=True)
class _Index:
    fqn: str


def write_layout(folder, count):
    entries = {_Index(str(i)): NS(relative_path=f"__{i}_0.distcp", offset=0, length=4)
               for i in range(count)}
    for ref in entries.values():
        (folder / ref.relative_path).write_bytes(b"test")
    layout = NS(storage_data=entries, state_dict_metadata={k.fqn: None for k in entries})
    (folder / ".metadata").write_bytes(pickle.dumps(layout))


def write_actor(actor, step, contents):
    actor.mkdir()
    for part in contents:
        folder = actor / part / "dist_ckpt"
        folder.mkdir(parents=True)
        (folder / "common.pt").write_bytes(b"test")
        write_layout(folder, 1)
    manifest = dict(global_step=step, save_contents=contents, world_size=1,
                    saved_any_dist_ckpt=True, role="actor")
    (actor / "transformer_config.json").write_text("{}")
    (actor / "ckpt_contents.json").write_text(json.dumps(manifest))


def writer(step, calls):
    def save(path, full):
        calls.append((step, full))
        write_actor(path / "actor", step, ["model", "extra"] + (["optimizer"] if full else []))
        if full:
            (path / "data.pt").write_bytes(b"progress")
    return save


def test_dcp_uses_storage_index_not_process_count(tmp_path):
    writer(10, [])(tmp_path, True)
    actor = tmp_path / "actor"
    manifest = actor / "ckpt_contents.json"
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), world_size=16)))
    for part, count in (("extra", 8), ("model", 32), ("optimizer", 32)):
        write_layout(actor / part / "dist_ckpt", count)
    verify_checkpoint(tmp_path, 10, True)
    extra = actor / "extra/dist_ckpt"
    shard = extra / "__7_0.distcp"
    shard.write_bytes(b"abc")
    with pytest.raises(ValueError, match="shard size"):
        verify_checkpoint(tmp_path, 10, True)
    shard.rename(extra / "__9_0.distcp")
    with pytest.raises(ValueError, match="shards"):
        verify_checkpoint(tmp_path, 10, True)
    (extra / ".metadata").write_bytes(b"broken")
    with pytest.raises(ValueError, match="metadata"):
        verify_checkpoint(tmp_path, 10, True)


def test_history_replay_and_safe_rotation(tmp_path):
    calls = []
    for step, value in enumerate([86, 88, 95, 88, 94, 104, 83]):
        row = record(step * 10, value)
        state = publish(tmp_path, row, writer(step * 10, calls))
        assert publish(tmp_path, row, writer(step * 10, calls)) == state
    assert calls == [(10, True), (20, True), (50, True), (60, False)]
    assert state["best"]["step"] == 50 and len(state["history"]) == 7
    assert state["changes"] == [dict(record(60, 83), previous_step=50, delta=-21,
                                     path="changes/global_step_60")]
    assert [p.name for p in (tmp_path / "best").iterdir()] == ["global_step_50"]
    check_resume(tmp_path / state["best"]["path"])
    change = tmp_path / state["changes"][0]["path"]
    verify_checkpoint(change, 60, False)
    assert not (change / "actor/optimizer").exists() and not (change / "data.pt").exists()
    with pytest.raises(ValueError):
        check_resume(change)
    with pytest.raises(ValueError):
        check_resume(Path("global_step_50"))


def test_reserve_space_for_replacement_and_keep_final_separate(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_SINGLE_HOST", "1")
    monkeypatch.setattr("shutil.disk_usage", lambda path: NS(free=812 * 2**30))
    with pytest.raises(ValueError, match="1128 GiB"):
        check_selection_storage(tmp_path, 3)
    monkeypatch.setattr("shutil.disk_usage", lambda path: NS(free=1200 * 2**30))
    check_selection_storage(tmp_path, 3)
    with pytest.raises(ValueError, match="1232 GiB"):
        check_selection_storage(tmp_path, 5)
    (tmp_path / "selection/index.json").write_text("{}")
    with pytest.raises(ValueError, match="fresh"):
        check_selection_storage(tmp_path, 3)


def test_neighbor_threshold_tie_and_dual_roles(tmp_path):
    calls = []
    for step, score in [(0, 100), (10, 110), (20, 110), (30, 95), (40, 79), (50, 130), (60, 131)]:
        state = publish(tmp_path, record(step, score), writer(step, calls), keep=2)
    assert [c["step"] for c in state["changes"]] == [50, 40]
    assert state["best"]["step"] == 60
    assert (tmp_path / "changes/global_step_50/actor/model").is_dir()
    assert not (tmp_path / "best/global_step_50").exists()
    assert (20, True) not in calls and (30, False) not in calls
    # Compare 80 to the adjacent 131, not to any other archived checkpoint.
    state = publish(tmp_path, record(70, 80), writer(70, calls), keep=2)
    assert [c["step"] for c in state["changes"]] == [50, 70]
    assert not (tmp_path / "changes/global_step_40").exists()
    assert (tmp_path / "best/global_step_60").is_dir()


def test_do_not_discard_best_on_partial_write_or_wrong_owner(tmp_path):
    publish(tmp_path, record(10, 100), writer(10, []))
    first = (tmp_path / "index.json").read_bytes()
    active = tmp_path / "best/global_step_10"

    def incomplete(folder, full):
        writer(20, [])(folder, full)
        (folder / "actor/optimizer/dist_ckpt/__0_0.distcp").unlink()

    with pytest.raises(ValueError, match="shards"):
        publish(tmp_path, record(20, 101), incomplete)
    assert (tmp_path / "index.json").read_bytes() == first
    verify_checkpoint(active, 10, True)
    (active / ".pi-owner").write_text("foreign")
    with pytest.raises(ValueError, match="unowned"):
        publish(tmp_path, record(20, 101), writer(20, []))
    assert active.is_dir()


def test_validation_rejects_drift_and_partial_batches(tmp_path):
    path = write_validation(tmp_path, 10, 77)
    summary = validation_summary(path, 10)
    assert summary["correct"] == 77 and summary["total"] == 200
    state = select({}, summary)
    for bad in (dict(summary, step=9), dict(summary, correct=78),
                dict(summary, step=20, dataset="new")):
        with pytest.raises(ValueError):
            select(state, bad)
    with pytest.raises(ValueError):
        validation_summary(path, 20)
    lines = path.read_text().splitlines()
    # Optional round cost must not affect strict accuracy.
    path.write_text("\n".join(lines[:-1] + [json.dumps(dict(json.loads(lines[-1]), score=0.95))]))
    assert validation_summary(path, 10) == summary
    for bad in (lines[:-1], lines[:-1] + [lines[0]], lines + [lines[0]]):
        path.write_text("\n".join(bad))
        with pytest.raises(ValueError):
            validation_summary(path, 10)


ENGINE = """class Engine:
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        self.checkpoint_mananager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )
"""

TRAINER = """class Trainer:
    async def _fit_validate(self, val_before_train=False, *, final=False):
        if getattr(self, "_pi_v8_validated_version", None) == self.current_param_version:
            return
        self._pi_v8_validated_version = self.current_param_version
        if self.hybrid:
            await self._trainer_side_validate()
        else:
            val_metrics = {}
            self.logger.log(data=val_metrics, step=self.current_param_version)

    async def _trainer_side_validate(self):
        pass
"""


def test_hook_writes_verified_data_and_restores_worker(tmp_path, monkeypatch):
    env = {}
    source = selection_source(TRAINER, 8, 3)
    assert source == selection_source(source, 8, 3)
    assert selection_engine(ENGINE) == selection_engine(selection_engine(ENGINE))
    with pytest.raises(RuntimeError):
        selection_engine(ENGINE.replace("mananager", "manager"))
    with pytest.raises(RuntimeError):
        selection_source(TRAINER.replace("self.logger.log", "self.logger.info"), 8, 3)
    exec(source + selection_engine(ENGINE), env)
    trainer, engine = env["Trainer"](), env["Engine"]()
    manager = NS(checkpoint_config=NS(async_save=False), previous_saved_paths=["native"],
                 checkpoint_save_contents=["model", "optimizer", "extra"])
    engine.checkpoint_mananager = manager
    trainer.config = NS(trainer=NS(default_local_dir=str(tmp_path / "checkpoints"),
                                   validation_data_dir=str(tmp_path / "validation")))
    trainer.logger = NS(log=lambda **kw: None)
    trainer.actor_rollout_wg = engine
    calls = []

    def save(local_path, global_step, **options):
        calls.append(global_step)
        assert not manager.previous_saved_paths
        manager.previous_saved_paths.append(local_path)
        write_actor(Path(local_path), global_step, manager.checkpoint_save_contents)

    manager.save_checkpoint = save
    monkeypatch.setitem(sys.modules, "ray", NS(get=lambda result: result))
    trainer.rollouter = NS(save_checkpoint=NS(remote=lambda path: (Path(path) / "data.pt").write_bytes(b"data")))
    for step, correct in [(0, 86), (10, 90), (20, 70)]:
        trainer.current_param_version = step
        trainer.hybrid = step == 10
        write_validation(tmp_path / "validation", step, correct)
        asyncio.run(trainer._fit_validate())
        asyncio.run(trainer._fit_validate(final=True))
        assert manager.previous_saved_paths == ["native"]
        assert manager.checkpoint_save_contents == ["model", "optimizer", "extra"]
    assert calls == [10, 20]
    selection = tmp_path / "selection"
    verify_checkpoint(selection / "best/global_step_10", 10, True)
    verify_checkpoint(selection / "changes/global_step_20", 20, False)
    assert not (tmp_path / "checkpoints").exists()
    with pytest.raises(OSError):
        with selected_contents(manager, tmp_path / ".pi-changes-xyz/actor"):
            assert "optimizer" not in manager.checkpoint_save_contents
            raise OSError("failed save")
    with selected_contents(manager, tmp_path / "global_step_30/actor"):
        assert manager.previous_saved_paths == ["native"]
        assert "optimizer" in manager.checkpoint_save_contents


def test_pi06_parent_best_validation_and_adjacent_changes(tmp_path):
    groups = {"06": {str(i): ["named", str(i)] for i in range(200)}}
    state = {}
    for step, correct in enumerate((117, 96, 119, 135, 118, 119)):
        result = validation_summary(write_validation(tmp_path, 10 * step, correct), step * 10, groups=groups)
        state = select(state, result)
        if step == 1:
            assert state["best"]["source"] == "PI04/global_step_50"
    assert state["best"]["step"] == 30
    assert [c["delta"] for c in state["changes"]] == [23, -21, -17]
    groups["06"]["3"][1] = "changed"
    with pytest.raises(ValueError, match="PI06"):
        validation_summary(tmp_path / "0.jsonl", 0, groups=groups)


def test_pi06_relocate_only_after_commit_and_verify_owner(tmp_path, monkeypatch):
    from llin_verl import pi_v8_checkpoints as ck
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setenv("PI06_ADAM_STORE", str(store))
    real = ck.relocate_adam
    monkeypatch.setattr(ck, "relocate_adam", lambda path, store: real(path, store, 4))
    root = tmp_path / "selection"
    try:
        (tmp_path / "probe").symlink_to(store, target_is_directory=True)
    except OSError:
        pytest.skip("no symlink privilege")
    calls = []
    for step in (0, 10, 20):
        state = publish(root, dict(record(step, 100 + step), primary="06"), writer(step, calls))
    assert calls == [(10, True), (20, True)]
    best = root / state["best"]["path"]
    verify_checkpoint(best, 20, True)
    assert not (root / "best/global_step_10").exists()
    assert (best / "actor/optimizer/dist_ckpt/__0_0.distcp").read_bytes() == b"test"
    (store / ".pi-owner").write_text("wrong")
    with pytest.raises(ValueError, match="shard"):
        verify_checkpoint(best, 20, True)


def test_pi06_warm_start_does_not_restore_sampler_or_policy_number():
    from scripts.prepare_pi_v8_epoch import parent_source
    src = """class Trainer:
    async def load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0
        raise RuntimeError()
"""
    namespace = {}
    exec(parent_source(src), namespace)
    obj = namespace["Trainer"]()
    obj.current_param_version = 0
    obj.trigger_parameter_sync_step = 1
    obj.config = NS(trainer=NS(resume_mode="disable"))
    loaded = []
    obj.actor_rollout_wg = NS(load_checkpoint=lambda path, **kw: loaded.append((path, kw)))
    assert asyncio.run(obj.load_checkpoint()) == 0
    assert loaded == [("/parent/global_step_50/actor", {"del_local_after_load": False})]
    assert obj.current_param_version == 0


def test_pi06_start_accepts_explicit_zero_probe_and_rejects_probe(tmp_path, monkeypatch):
    from scripts import prepare_pi_v8_epoch as run
    (tmp_path / "validation06.parquet").touch()
    monkeypatch.setenv("PI06_PARENT", "/parent/global_step_50")
    monkeypatch.setenv("PI06_ADAM_STORE", "/store")
    monkeypatch.setenv("PI_V8_LAYOUT", "shared16")
    monkeypatch.setenv("PI_SINGLE_HOST", "1")
    monkeypatch.setattr(sys, "argv", ["run", "--bundle", str(tmp_path), "--out", "dest", "--trainer", "engine"])

    def checked(path):
        assert path == Path("/parent/global_step_50")
        raise RuntimeError("checkpoint check reached")

    monkeypatch.setattr(run, "check_resume", checked)
    monkeypatch.setenv("PI_V8_REWARD_PROBE", "0")
    with pytest.raises(RuntimeError, match="checkpoint check reached"):
        run.main()
    monkeypatch.setenv("PI_V8_REWARD_PROBE", "1")
    with pytest.raises(ValueError, match="PI06 requires"):
        run.main()


def test_pi06_parent_offset_recorded_for_full_only(tmp_path, monkeypatch):
    monkeypatch.setenv("PI06_PARENT", "/parent/global_step_50")
    manager = NS(rank=0, checkpoint_save_contents=["model", "optimizer", "extra"],
                 previous_saved_paths=[], checkpoint_config=NS(async_save=False))
    for name in (".pi-best-10", ".pi-changes-10", "global_step_15"):
        actor = tmp_path / name / "actor"
        actor.mkdir(parents=True)
        with selected_contents(manager, str(actor)):
            assert ("optimizer" in manager.checkpoint_save_contents) == ("changes" not in name)
        sidecar = actor / "pi06_parent.json"
        if "changes" in name:
            assert not sidecar.exists()
        else:
            assert json.loads(sidecar.read_text()) == {"parent": "PI04", "adam_offset": 50}
