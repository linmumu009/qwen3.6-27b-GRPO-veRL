"""Select PI v8 checkpoints only after a complete, comparable validation."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import tempfile
import time
from uuid import uuid4


def validation_summary(path, step, size=200, *, groups=None):
    """Read the same held-out IDs once each. UNKNOWN is a zero, not an exclusion."""
    ids = {}
    correct = 0
    passed = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            truth = row["gts"]
            if isinstance(truth, str):
                truth = json.loads(truth)
            key = truth["task_id"]
            state = row["judge_state"]
            score = row["score"]
            if (not key or key in ids or row["step"] != step
                    or state not in {"PASS", "FAIL", "UNKNOWN"}
                    or not (0 < score <= 1 if state == "PASS" else score == 0)
                    or truth["contract"] != row["reward_contract"]):
                raise ValueError(f"inconsistent validation row at policy {step}")
            ids[key] = (truth["contract"], truth["payload_sha256"])
            correct += int(state == "PASS")
            if state == "PASS":
                passed.add(key)
    if groups is not None and set(groups) == {"06"}:
        if len(ids) != size or {k: list(v) for k, v in ids.items()} != groups["06"]:
            raise ValueError("PI06 validation incomplete or changed")
        print("[PI06_VALIDATION]", step, correct, "of", size, flush=True)
        digest = hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest()
        return dict(step=step, correct=correct, total=size, dataset=digest, primary="06")
    if groups is not None:
        if (set(groups) != {"01", "04"} or any(len(g) != size for g in groups.values())
                or len(ids) != 2 * size or {k: list(v) for k, v in ids.items()} != {**groups["01"], **groups["04"]}):
            raise ValueError("dual validation incomplete or changed")
        correct = len(passed.intersection(groups["04"]))
        legacy = len(passed.intersection(groups["01"]))
        print("[PI04_VALIDATION]", step, "04", correct, "01", legacy, "each of", size, flush=True)
        digest = hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest()
        return dict(step=step, correct=correct, total=size, dataset=digest,
                    primary="04", correct01=legacy, total01=size)
    if len(ids) != size:
        raise ValueError(f"incomplete validation at policy {step}: {len(ids)} of {size}")
    digest = hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()
    return dict(step=step, correct=correct, total=size, dataset=digest)


def select(state, result, change_pp=8, keep=3):
    """Always compare with the adjacent validation, including unsaved versions."""
    if not 1 <= change_pp <= 100 or keep < 1:
        raise ValueError("expected 1..100 percentage points and a positive archive size")
    history = state.get("history", [])
    best = state.get("best")
    changes = list(state.get("changes", []))
    previous = history[-1] if history else None
    delta = 0
    if previous:
        if (result["dataset"], result["total"]) != (previous["dataset"], previous["total"]):
            raise ValueError("validation set or scorer changed during selection")
        if result == previous:
            return state
        if result["step"] <= previous["step"]:
            raise ValueError("conflicting or out-of-order validation")
        delta = result["correct"] - previous["correct"]
    step = result["step"]
    if step == 0 and result.get("primary") == "06":
        best = dict(result, source="PI04/global_step_50")
    if step > 0 and (not best or result["correct"] > best["correct"]):
        best = dict(result, path=f"best/global_step_{step}")
    if previous and abs(delta) * 100 >= change_pp * result["total"]:
        changes.append(dict(result, previous_step=previous["step"], delta=delta,
                            path=f"changes/global_step_{step}"))
        changes.sort(key=lambda x: (-abs(x["delta"]), x["step"]))
    return dict(history=[*history, result], best=best, changes=changes[:keep],
                change_pp=change_pp, keep=keep)


class _Record:
    """Inert stand-in for torch DCP objects. Only named storage fields are used."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _LayoutReader(pickle.Unpickler):
    def find_class(self, module, name):
        # Never import or invoke a reducer from a checkpoint.
        return _Record


def _owned_adam_link(shard, part):
    """Only published PI06 best checkpoints can refer to the private optimizer volume."""
    if part != "optimizer" or not os.environ.get("PI06_ADAM_STORE"):
        return False
    path = shard.parents[3]
    store = Path(os.environ["PI06_ADAM_STORE"])
    dest = store / shard.name
    return (path.parent.name == "best" and path.name.startswith("global_step_")
            and dest.is_file() and not dest.is_symlink() and shard.readlink() == dest
            and (path / ".pi-owner").read_text() == (store / ".pi-owner").read_text()
            and (store / ".version").read_text() == path.name)


def relocate_adam(path, store, need=320 * 2**30):
    """Relocate only verified, committed Adam shards after the previous best is retired.

    A single owned volume is reused. Each source remains readable until its verified
    destination is atomically linked. Never follow a link to an unrelated volume.
    """
    run = (path / ".pi-owner").read_text()
    owner = store / ".pi-owner"
    if not owner.exists() and not any(store.iterdir()):
        with owner.open("x") as f:
            f.write(run)
    if (not store.is_absolute() or store.resolve() != store or owner.is_symlink()
            or not run or owner.read_text() != run or path.parent.name != "best"):
        raise ValueError("wrong PI06 optimizer volume")
    folder = path / "actor/optimizer/dist_ckpt"
    files = sorted(folder.glob("*.distcp"), key=lambda p: (-p.stat().st_size, p.name))
    if any(p.is_symlink() for p in files) or sum(p.stat().st_size for p in files) < need:
        raise ValueError("unexpected PI06 optimizer layout")
    version = store / (".version-" + uuid4().hex)
    version.write_text(path.name)
    os.replace(version, store / ".version")
    moved = 0
    for p in files:
        if moved >= need:
            break
        dest = store / p.name
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=store, delete=False) as tmp, p.open("rb") as src:
            for block in iter(lambda: src.read(8 << 20), b""):
                digest.update(block)
                tmp.write(block)
            tmp.flush()
            os.fsync(tmp.fileno())
        with open(tmp.name, "rb") as src:
            if hashlib.file_digest(src, "sha256").digest() != digest.digest():
                raise ValueError("PI06 optimizer copy mismatch")
        os.replace(tmp.name, dest)
        link = folder / (".link-" + uuid4().hex)
        link.symlink_to(dest)
        os.replace(link, p)
        moved += dest.stat().st_size
    print("[PI06_ADAM_STORE]", path.name, moved, flush=True)


def _verify_layout(folder, part):
    """DCP may deduplicate replicas or split a rank over several storage files."""
    try:
        with (folder / ".metadata").open("rb") as stream:
            layout = _LayoutReader(stream).load()
        extents = {}
        keys = set()
        for key, entry in layout.storage_data.items():
            keys.add(key.fqn)
            name, start, size = entry.relative_path, entry.offset, entry.length
            if (type(name) is not str or type(start) is not int or type(size) is not int
                    or start < 0 or size <= 0):
                raise ValueError(f"invalid {part} storage record")
            extents.setdefault(name, []).append((start, start + size))
        if not keys or keys != set(layout.state_dict_metadata):
            raise ValueError(f"incomplete {part} storage index")
    except (EOFError, OSError, pickle.UnpicklingError, AttributeError, TypeError) as exc:
        raise ValueError(f"invalid {part} checkpoint metadata") from exc
    shards = {p.name: p for p in folder.glob("*.distcp")}
    if shards.keys() != extents.keys():
        raise ValueError(f"missing or unexpected {part} shards")
    for name, ranges in extents.items():
        shard = shards[name]
        if not shard.is_file() or (shard.is_symlink() and not _owned_adam_link(shard, part)):
            raise ValueError(f"invalid {part} shard {name}")
        end = 0
        for start, stop in sorted(ranges):
            if start < end:
                raise ValueError(f"overlapping {part} storage ranges in {name}")
            end = stop
        if shard.stat().st_size != end:
            raise ValueError(f"incorrect {part} shard size for {name}")


def verify_checkpoint(path, step, full):
    """Check Megatron's final manifest and the synchronous single-host DCP layout."""
    actor = path / "actor"
    manifest = json.loads((actor / "ckpt_contents.json").read_text(encoding="utf-8"))
    parts = {"model", "extra"}
    if full:
        parts.add("optimizer")
    if (manifest["global_step"] != step or set(manifest["save_contents"]) != parts
            or manifest["role"] != "actor" or not manifest["saved_any_dist_ckpt"]
            or manifest["world_size"] < 1):
        raise ValueError("inconsistent PI actor checkpoint manifest")
    files = [actor / "transformer_config.json"]
    if full:
        files.append(path / "data.pt")
    for part in parts:
        folder = actor / part / "dist_ckpt"
        _verify_layout(folder, part)
        files.append(folder / "common.pt")
    if not all(f.is_file() and f.stat().st_size > 0 for f in files):
        raise ValueError(f"incomplete PI checkpoint at policy {step}")


@contextmanager
def _reuse_cpu_adam_slots(hybrid, expected_step):
    """Keep MindSpeed's two metadata loads from casting CPU Adam slots to NPU.

    DistributedOptimizer passes its *own* state back to the inner optimizer
    while building the DCP template and while applying the saved groups. The
    actual tensors travel separately through load_parameter_state_from_dp_reshardable.
    """
    from unittest.mock import patch

    if hybrid.offload_fraction != 1 or hybrid.gpu_optimizer is not None or not hybrid.param_update_in_fp32:
        raise ValueError("PI resume requires fully CPU-offloaded FP32 Adam")
    steps = set()

    def load_groups(state_dict):
        # Keep the original parameter objects and CPU AdamW aliases. Never
        # discard a real incoming state dict if the upstream protocol changes.
        groups, slots = state_dict["param_groups"], state_dict["state"]
        if not slots or len(slots) != len(hybrid.state):
            raise ValueError("unexpected CPU Adam slot count")
        steps.clear()
        for dst, src in zip(hybrid.param_groups, groups, strict=True):
            for param, index in zip(dst["params"], src["params"], strict=True):
                live = hybrid.state[param]
                if slots[index] is not live:
                    raise ValueError("CPU Adam load supplied new tensors instead of local slots")
                if live["master_param"] is not hybrid.param_to_inner_param[param]:
                    raise ValueError("CPU Adam master parameter is detached")
                if any(live[k].device.type != "cpu" for k in ("master_param", "exp_avg", "exp_avg_sq")):
                    raise ValueError("expected CPU Adam tensors")
            dst.update({k: v for k, v in src.items() if k != "params"})
            if src["params"]:
                steps.add(float(src.get("step", -1)))
        hybrid._sync_hdo_param_groups_to_sub_optimizers()

    with patch.object(hybrid, "load_state_dict", load_groups):
        yield
    # dp_reshardable keeps step local (it may still be the placeholder step).
    # Restore the saved group step only after DCP has copied all tensor shards.
    if steps != {expected_step}:
        raise ValueError(f"CPU Adam steps {steps} do not match policy {expected_step}")
    for slot in hybrid.state.values():
        slot["step"].fill_(expected_step)
    print(f"[PI_V8_CPU_ADAM] restored {len(hybrid.state)} CPU slots at step {expected_step}", flush=True)


@contextmanager
def resume_cpu_adam(manager, local_path):
    """Scope the workaround to the single-host PI actor's checkpoint read."""
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    step = json.loads((Path(local_path) / "ckpt_contents.json").read_text())["global_step"]
    parent = Path(local_path) == Path("/parent/global_step_50/actor")
    audited = parent or (Path(local_path).parent / "pi04_resume.json").is_file()
    if parent and step != 50:
        raise ValueError("unexpected PI04 parent version")
    offset = Path(local_path) / "pi06_parent.json"
    if offset.is_file():
        if parent or json.loads(offset.read_text()) != {"parent": "PI04", "adam_offset": 50}:
            raise ValueError("invalid PI06 parent metadata")
        step += 50
        audited = True
    hybrids = []
    with ExitStack() as stack:
        for optim in getattr(manager.optimizer, "chained_optimizers", [manager.optimizer]):
            if isinstance(optim.optimizer, HybridDeviceOptimizer):
                hybrids.append(optim.optimizer)
                stack.enter_context(_reuse_cpu_adam_slots(optim.optimizer, step))
        if audited and not (hybrids and manager.should_load_model and manager.should_load_optimizer
                            and manager.should_load_extra):
            raise ValueError("PI04 requires model, CPU Adam and RNG restore")
        yield
    if audited:
        slots = [s for h in hybrids for s in h.state.values()]
        if not slots or any(s["step"].item() != step for s in slots):
            raise ValueError("PI04 Adam slot counter mismatch")
        print(f"[PI04_LOADED] rank={manager.rank} policy={step} slots={len(slots)} model+Adam+RNG", flush=True)


@contextmanager
def selected_contents(manager, local_path):
    """Worker-side scope. Isolate selected checkpoints from veRL's FIFO retention."""
    parent = Path(local_path).parent.name
    def mark_parent():
        if (os.environ.get("PI06_PARENT") == "/parent/global_step_50"
                and "optimizer" in manager.checkpoint_save_contents and manager.rank == 0):
            (Path(local_path) / "pi06_parent.json").write_text(json.dumps(dict(parent="PI04", adam_offset=50)))

    if not parent.startswith((".pi-best-", ".pi-changes-")):
        yield
        mark_parent()
        return
    if manager.checkpoint_config.async_save:
        raise ValueError("PI checkpoint selection requires synchronous saving")
    contents, paths = manager.checkpoint_save_contents, manager.previous_saved_paths
    try:
        manager.previous_saved_paths = []
        manager.checkpoint_save_contents = ["model", "extra"]
        if parent.startswith(".pi-best-"):
            manager.checkpoint_save_contents.append("optimizer")
        yield
        mark_parent()
    finally:
        manager.checkpoint_save_contents = contents
        manager.previous_saved_paths = paths


def _owned(state):
    """Only the two managed namespaces may participate in retention."""
    for role, items in (("best", [state.get("best")]), ("changes", state.get("changes", []))):
        for item in items:
            if not item:
                continue
            step = item["step"]
            if role == "best" and step == 0 and item.get("primary") == "06" and item.get("source") == "PI04/global_step_50":
                continue  # read-only parent, never managed by this run
            if type(step) is not int or step <= 0 or item["path"] != f"{role}/global_step_{step}":
                raise ValueError("invalid managed checkpoint path")
            yield item["path"]


def _commit_directory(stage, target):
    # Windows scanners can briefly keep a newly written shard open during local replay.
    for attempt in range(5):
        try:
            return stage.rename(target)
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32) or attempt == 4:
                raise
            time.sleep(0.05 * 2**attempt)


def publish(root, result, save, change_pp=8, keep=3):
    """Single trainer writer. Publish all new artifacts before retiring old ones."""
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    index = root / "index.json"
    state = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    updated = select(state, result, change_pp, keep)
    if updated == state:
        return updated
    before, after = set(_owned(state)), set(_owned(updated))
    run = updated["run"] = state.get("run") or uuid4().hex
    for rel in before | after:
        path = root / rel
        if path.is_symlink() or path.parent.is_symlink() or path.resolve() != path:
            raise ValueError("selected checkpoint may not be a link")
        if rel in before and (path / ".pi-owner").read_text(encoding="utf-8") != run:
            raise ValueError("refusing to retire an unowned checkpoint")
    for rel in sorted(after - before):
        target = root / rel
        role = target.parent.name
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        stage = Path(tempfile.mkdtemp(prefix=f".pi-{role}-", dir=target.parent))
        # Keep an incomplete staging directory on failure for operator inspection.
        save(stage, role == "best")
        verify_checkpoint(stage, result["step"], role == "best")
        (stage / ".pi-owner").write_text(run, encoding="utf-8")
        _commit_directory(stage, target)
    temp = root / f".index-{uuid4().hex}"
    with temp.open("x", encoding="utf-8") as f:
        json.dump(updated, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, index)
    for rel in sorted(before - after):
        shutil.rmtree(root / rel)
    best = updated["best"]
    if best and best.get("primary") == "06" and best.get("path") in after - before:
        path = root / best["path"]
        relocate_adam(path, Path(os.environ["PI06_ADAM_STORE"]))
        verify_checkpoint(path, result["step"], full=True)
    return updated


def after_validation(trainer, change_pp=8, keep=3):
    """Run inside the trainer after the rollouter has finished writing its JSONL."""
    import ray

    config = trainer.config.trainer
    step = int(trainer.current_param_version)
    root = Path(config.default_local_dir).parent / "selection"
    mapping = root.parent / "inputs/validation_groups.json"
    groups = json.loads(mapping.read_text(encoding="utf-8")) if mapping.is_file() else None
    result = validation_summary(Path(config.validation_data_dir) / f"{step}.jsonl", step, groups=groups)

    def save(path, full):
        trainer.actor_rollout_wg.save_checkpoint(
            str(path / "actor"), None, step, max_ckpt_to_keep=None
        )
        if full:
            ray.get(trainer.rollouter.save_checkpoint.remote(str(path)))

    state = publish(root, result, save, change_pp, keep)
    print("[PI_V8_SELECTION]", step, result["correct"], "of", result["total"],
          "retained", sorted(_owned(state)), flush=True)
