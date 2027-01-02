#!/usr/bin/env bash
# Run on huawei-05 inside a fresh PI06 run folder with private work, source and verified bundle.
set -Eeuo pipefail
umask 077
name=$(basename "$PWD")
[[ "$name" =~ ^pi06-step50-shared16-[0-9]{8}-[0-9]{2}$ ]]
attempt=${1:-r1}
[[ "$attempt" =~ ^r[1-9][0-9]*$ ]]
code=$PWD
exec 9>epoch.lock
flock -n 9
[[ ! -e "$attempt.log" && ! -e "$attempt" ]]
exec >"$attempt.log" 2>&1
stage(){ echo "$(date -Is) $attempt $*" | tee status; }
trap 'stage failure_at_line_$LINENO' ERR
stage preflight
: "${STEP15_HF:?Step15 export}" "${CAL_IMAGE:?training image}" "${BRIDGE:?Megatron bridge}"
[[ -f "$BRIDGE/megatron/bridge/__init__.py" && -f "$STEP15_HF/model.safetensors.index.json" ]]
[[ -d source/verl && -d work/llin_verl && -s bundle/validation06.parquet && ! -e bundle/validation01.parquet && ! -e bundle/validation04.parquet ]]
(cd "$code" && sha256sum -c --quiet inputs.sha256 runtime.sha256)
grep -q 'two concurrent packs' live.log
grep -q 'correct_with_business_evidence.*950.*read_only_refusal.*50' reference.log
grep -q '^train 800 ' inputs.log
grep -q '^validation 200 ' inputs.log
test "$(npu-smi info | grep -c 'No running processes found in NPU')" -eq 8
test "$(npu-smi info -m | awk '$5=="Ascend910" {print $4}' | sort -nu | wc -l)" -eq 16
base=llin/qwen3.6-27b-verl-grpo/runs
parent=/data1/$base/pi04-step15-shared16-20261225-01/r3/selection
python3 -B - "$parent" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
index = json.loads((root / "index.json").read_text())
best = index["best"]
if (best["step"] != 50 or best["path"] != "best/global_step_50" or best["primary"] != "04"
        or best["correct"] != max(row["correct"] for row in index["history"])
        or (root / best["path"] / ".pi-owner").read_text() != index["run"]):
    raise ValueError("unexpected PI04 best")
PY
out=/data1/$base/$name/$attempt
selection=$out/selection
changes=/data3/$base/$name/$attempt/changes
store=/data/$base/$name/$attempt/best-adam
[[ ! -e "$out" && ! -e "$changes" && ! -e "$store" ]]
for spec in /data:355 /data1:620 /data4:5; do
  test "$(df -BG --output=avail "${spec%:*}" | tail -1 | tr -dc 0-9)" -gt "${spec#*:}"
done
# Size all three retained models plus the temporary replacement on the same
# filesystem. Only a published, comparable PI06 weight-only save may size it.
gib=$((1024**3))
needed=$((220*gib))
if [[ -n "${PI06_CHANGE_EXAMPLE:-}" ]]; then
  sample=$(realpath -e "$PI06_CHANGE_EXAMPLE")
  [[ "$sample" == /data3/"$base"/pi06-step50-shared16-*/r*/changes/global_step_* ]]
  [[ -s "$sample/.pi-owner" && -s "$sample/actor/ckpt_contents.json" && -s "$sample/actor/model/dist_ckpt/.metadata" ]]
  if [[ -d "$sample/actor/optimizer" ]]; then
    [[ -z "$(find "$sample/actor/optimizer" ! -type d -print -quit)" ]]
  fi
  [[ "$(stat -c %d "$sample")" == "$(stat -c %d /data3)" ]]
  size=$(du -sB1 "$sample" | cut -f1)
  (( size > 50*gib ))
  needed=$((4*((size+gib-1)/gib)*gib + 6*gib))
fi
available=$(df -B1 --output=avail /data3 | tail -1 | tr -dc 0-9)
echo "PI06 change store available=$available required=$needed"
(( available >= needed ))
mkdir -p "$attempt" "$changes" "$selection/changes" "$store"
ln -s "$changes" "$attempt/changes"
ln -s "$store" "$attempt/best-adam"
ln -s "$out" "$attempt/output"
ln -s "$selection" "$attempt/selection"
# Fresh veRL source per attempt. The launcher applies run-specific hooks to this copy.
cp -a source "$attempt/source"
allocator=/vllm-ascend/vllm_ascend/device_allocator/camem.py
docker run --rm --network none --cap-drop ALL --entrypoint cat "$CAL_IMAGE" "$allocator" > "$attempt/camem.py"
python3 -B "$code/work/scripts/patch_pi04_shared.py" "$attempt/source" "$attempt/camem.py"
stage starting
docker run --name "$name-$attempt" --rm --runtime ascend --network none --hostname pi-train --add-host pi-train:127.0.0.1 \
 --ulimit core=0 --shm-size=192g --memory=1650g --cpus=200 --cap-drop ALL --security-opt no-new-privileges \
 -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
 -e PI_V8_LAYOUT=shared16 -e PI_V8_ROLLOUT_TP=4 -e PI_V8_CANDIDATES=12 -e PI_V8_EFFICIENCY=off \
 -e PI_V8_GENERATION_BUDGET=8192 -e PI_TRAIN_TIMEOUT_SECONDS=1800 -e AGENT_TIMEOUT_SECONDS=900 \
 -e PI_ISOLATE_VALIDATION=1 \
 -e VLLM_ASCEND_ENABLE_NZ=0 -v "$PWD/$attempt/camem.py:$allocator:ro" \
 -e PI_V8_CHANGE_PP=8 -e PI_V8_KEEP_CHANGES=3 -e RUN_NAME="$name-$attempt" \
 -e PI06_PARENT=/parent/global_step_50 -v "$parent/best/global_step_50:/parent/global_step_50:ro" \
 -e PI06_ADAM_STORE="$store" -v "$store:$store" \
 -v "$code/work:/work:ro" -v "$PWD/$attempt/source:/source" -v "$out:/out" \
 -v "$changes:/out/selection/changes" \
 -v "$STEP15_HF:/model:ro" -v "$PWD/bundle:/bundle:ro" -v "$BRIDGE:/bridge:ro" \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
 -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro \
 -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /etc/hccn.conf:/etc/hccn.conf:ro \
 -w /work "$CAL_IMAGE" bash -ec 'python3 -B scripts/patch_pi04_shared.py --roundtrip
    exec bash /work/scripts/run_pi_v8_grpo_single_host.sh --full'
stage trainer_exited
ckpt=$(cat "$out/checkpoints/latest_checkpointed_iteration.txt")
[[ "$ckpt" =~ ^[1-9][0-9]*$ ]]
for split in 0 "$ckpt"; do test "$(wc -l < "$out/validation/$split.jsonl")" -eq 200; done
test -s "$selection/index.json"
test -s "$out/checkpoints/global_step_$ckpt/data.pt"
test -s "$out/checkpoints/global_step_$ckpt/actor/optimizer/dist_ckpt/.metadata"
test -s "$out/checkpoints/global_step_$ckpt/actor/pi06_parent.json"
python3 -B - "$selection/index.json" "$ckpt" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))["history"]
last = int(sys.argv[2])
if ([x["step"] for x in rows] != [*range(0, last, 10), last]
        or any(x["primary"] != "06" or x["total"] != 200 for x in rows)):
    raise ValueError("incomplete PI06 validation history")
PY
stage completed_policy_"$ckpt"
