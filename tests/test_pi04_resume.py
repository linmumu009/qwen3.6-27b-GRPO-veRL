import json
from types import SimpleNamespace

import pytest

from scripts.prepare_pi_v8_epoch import check_selection_storage, resume_pi04
from scripts.recover_pi04 import check_batches, digest


def test_batch_alignment_accounts_for_filtered_batches(tmp_path):
    prompts = [f"prompt-{i}" for i in range(8)]
    files = []
    for batch in (1, 2):
        path = tmp_path / f"{batch}.jsonl"
        rows = [dict(input=f"user {p} assistant", step=batch, pi_v8_behavior_version=0,
                     trajectory_active_response_tokens=100 if batch == 2 else 0)
                for p in reversed(prompts[(batch-1)*4:batch*4]) for _ in range(8)]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        files.append(path)
    check_batches(files, prompts, list(range(8)), 1)
    with pytest.raises(ValueError, match="optimizer step"):
        check_batches(files, prompts, list(range(8)), 2)
    with pytest.raises(ValueError, match="prompt mismatch"):
        check_batches(files, prompts, list(reversed(range(8))), 1)
    with pytest.raises(ValueError, match="permutation"):
        check_batches(files, prompts, [0]*8, 1)


def test_reuse_checks_owner_and_still_reserves_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_SINGLE_HOST", "1")
    selection = tmp_path / "selection"
    best = selection / "best/global_step_10"
    best.mkdir(parents=True)
    (selection / "index.json").write_text(json.dumps(dict(best=dict(path="best/global_step_10"),
                                                         run="abc", keep=3)))
    (best / ".pi-owner").write_text("abc")
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=680 * 2**30))
    check_selection_storage(tmp_path, 3, best)
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=600 * 2**30))
    with pytest.raises(ValueError, match="668 GiB"):
        check_selection_storage(tmp_path, 3, best)
    (best / ".pi-owner").write_text("wrong")
    with pytest.raises(ValueError, match="owner"):
        check_selection_storage(tmp_path, 3, best)


def test_replay_overrides_old_offsets_and_rejects_changed_inputs(tmp_path, monkeypatch):
    out = tmp_path / "inputs"
    out.mkdir()
    files = ("train.parquet", "validation.parquet", "validation_groups.json")
    for name in files:
        (out / name).write_text("{}")
    best = tmp_path / "selection/best/global_step_10"
    best.mkdir(parents=True)
    (best / "data.pt").write_bytes(b"cursor")
    params = dict(batches=12, consumed=48, remaining=752, step=10, seed=20261214,
                  inputs={name: digest(out / name) for name in files}, cursor_sha256=digest(best / "data.pt"))
    (best / "pi04_resume.json").write_text(json.dumps(params))
    state = dict(history=[dict(step=10)], best=dict(step=10), change_pp=8)
    (tmp_path / "selection/index.json").write_text(json.dumps(state))
    monkeypatch.setattr("llin_verl.pi_v8_checkpoints.validation_summary", lambda *a, **k: dict(step=10))
    trainer = '''class Training:
    def save(self):
        if True:
            self.last_ckpt_version = self.current_param_version
    def load(self, global_step_folder):
        # PI resume: 120 consumed batches, 110 optimizer steps.
        assert global_step_folder == "/resume/global_step_110"
        self.global_steps = 120
        self.last_ckpt_version = self.current_param_version
'''
    feed = tmp_path / "feed.py"
    feed.write_text('''class Sampling:
    def load(self, global_step_folder):
        # PI resume: the next unused group is 481
        assert global_step_folder == "/resume/global_step_110"
        self.global_steps = 481
        print(f"[FullyAsyncRollouter] Setting global_steps")
        if True:
            self.train_dataloader.load_state_dict(dataloader_state_dict)
''')
    result = resume_pi04(trainer, feed, best, out, 8)
    assert "self.global_steps = 12\n" in result and "_pi_v8_validated_version = 10" in result
    assert "self.global_steps = 49\n" in feed.read_text() and "481" not in feed.read_text()
    (out / "train.parquet").write_bytes(b"different")
    with pytest.raises(ValueError, match="input changed"):
        resume_pi04(trainer, feed, best, out, 8)
    (best / "data.pt").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="cursor mismatch"):
        resume_pi04(trainer, feed, best, out, 8)


def test_first_best_keeps_original_owner_and_raw_cursor(tmp_path, monkeypatch):
    from scripts import recover_pi04 as recovery
    import pyarrow as pa
    import pyarrow.parquet as pq
    import shutil
    torch = pytest.importorskip("torch")
    prior, selection = tmp_path / "prior", tmp_path / "selection"
    folder = selection / "best/.pi-best-stage"
    folder.mkdir(parents=True)
    (prior / "inputs").mkdir(parents=True)
    (prior / "rollouts").mkdir()
    (prior / "inputs/validation_groups.json").write_text("{}")
    pq.write_table(pa.table({"prompt": [[{"content": "example"}]]}), prior / "inputs/train.parquet")
    shutil.copyfile(prior / "inputs/train.parquet", tmp_path / "train.parquet")
    torch.save({"cursor": 173}, folder / "data.pt")
    index = selection / "index.json"

    def result(path, step, groups):
        return dict(step=step, dataset="pi04", correct=147+int(step > 0), total=200)

    state = recovery.select({}, result(None, 0, None))
    state["run"] = "original"
    index.write_text(json.dumps(state))
    monkeypatch.setattr(recovery, "validation_summary", result)
    monkeypatch.setattr(recovery, "verify_checkpoint", lambda *a: None)
    monkeypatch.setattr(recovery, "recover_cursor", lambda *a: ({"cursor": 40}, dict(step=10)))
    recovery.promote(prior, selection, tmp_path, folder, 10)
    updated = json.loads(index.read_text())
    best = selection / updated["best"]["path"]
    assert updated["run"] == (best / ".pi-owner").read_text() == "original"
    assert [row["step"] for row in updated["history"]] == [0, 10]
    assert torch.load(best / "data.pt", weights_only=True)["cursor"] == 40
    assert torch.load(best / "data.prefetched.pt", weights_only=True)["cursor"] == 173
    with pytest.raises(ValueError, match="initial validation"):
        recovery.promote(prior, selection, tmp_path, folder, 10)
