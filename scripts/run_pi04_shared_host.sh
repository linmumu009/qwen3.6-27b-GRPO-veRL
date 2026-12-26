#!/usr/bin/env bash
# Run on huawei-05 inside a fresh PI04 run folder with private work, source and verified bundle.
set -Eeuo pipefail
umask 077
name=$(basename "$PWD")
[[ "$name" =~ ^pi04-step15-shared16-[0-9]{8}-[0-9]{2}$ ]]
attempt=${1:-r1}
[[ "$attempt" =~ ^r[1-9][0-9]*$ ]]
previous=${2:-}
code=${PI04_CODE_ROOT:-$PWD}
exec 9>epoch.lock
flock -n 9
[[ ! -e "$attempt.log" && ! -e "$attempt" ]]
exec >"$attempt.log" 2>&1
stage(){ echo "$(date -Is) $attempt $*" | tee status; }
trap 'stage failure_at_line_$LINENO' ERR
stage preflight
: "${STEP15_HF:?Step15 export}" "${CAL_IMAGE:?training image}" "${BRIDGE:?Megatron bridge}"
[[ -f "$BRIDGE/megatron/bridge/__init__.py" && -f "$STEP15_HF/model.safetensors.index.json" ]]
[[ -d source/verl && -d work/llin_verl && -s bundle/validation01.parquet && -s bundle/validation04.parquet ]]
(cd "$code" && sha256sum -c --quiet transfer.sha256)
grep -q 'two concurrent packs' live.log
grep -q 'correct_with_business_evidence.*950.*read_only_refusal.*50' reference.log
grep -q '^train 800 ' inputs.log
grep -q '^validation 400 ' inputs.log
test "$(npu-smi info | grep -c 'No running processes found in NPU')" -eq 8
test "$(npu-smi info -m | awk '$5=="Ascend910" {print $4}' | sort -nu | wc -l)" -eq 16
out=/data/llin/qwen3.6-27b-verl-grpo/runs/$name/$attempt
selection=/data1/llin/qwen3.6-27b-verl-grpo/runs/$name/$attempt/selection
changes="$PWD/$attempt/changes"
[[ ! -e "$out" && ! -e "$selection" ]]
resume=()
reserve=950
if [[ -n "$previous" ]]; then
  [[ "$previous" =~ ^r[1-9][0-9]*$ && "$previous" != "$attempt" ]]
  selection=$(realpath -e "$previous/selection")
  changes=$(realpath -e "$previous/changes")
  [[ "$selection" == /data1/llin/qwen3.6-27b-verl-grpo/runs/"$name"/r*/selection && "$changes" == "$PWD"/r*/changes ]]
  version=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["best"]["step"])' "$selection/index.json")
  [[ "$version" =~ ^[1-9][0-9]*$ ]]
  test -s "$selection/best/global_step_$version/pi04_resume.json"
  resume=(-e "PI_V8_RESUME_FROM=/out/selection/best/global_step_$version")
  reserve=490
fi
for spec in /data:500 /data1:$reserve /data4:220; do
  test "$(df -BG --output=avail "${spec%:*}" | tail -1 | tr -dc 0-9)" -gt "${spec#*:}"
done
mkdir -p "$attempt" "$changes" "$out/selection" "$selection/changes"
if [[ -n "$previous" ]]; then
  ln -s "$changes" "$attempt/changes"
  mkdir "$out/validation"
  cp "$previous/output/validation/"*.jsonl "$out/validation/"
  cp "$selection/best/global_step_$version/pi04_resume.json" "$attempt/"
fi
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
 -e VLLM_ASCEND_ENABLE_NZ=0 -v "$PWD/$attempt/camem.py:$allocator:ro" \
 -e PI_V8_CHANGE_PP=8 -e PI_V8_KEEP_CHANGES=3 -e RUN_NAME="$name-$attempt" \
 "${resume[@]}" -v "$code/work:/work:ro" -v "$PWD/$attempt/source:/source" -v "$out:/out" \
 -v "$selection:/out/selection" -v "$changes:/out/selection/changes" \
 -v "$STEP15_HF:/model:ro" -v "$PWD/bundle:/bundle:ro" -v "$BRIDGE:/bridge:ro" \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
 -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro \
 -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /etc/hccn.conf:/etc/hccn.conf:ro \
 -w /work "$CAL_IMAGE" bash -ec 'python3 -B scripts/patch_pi04_shared.py --roundtrip
    exec bash /work/scripts/run_pi_v8_grpo_single_host.sh --full'
stage trainer_exited
ckpt=$(cat "$out/checkpoints/latest_checkpointed_iteration.txt")
[[ "$ckpt" =~ ^[1-9][0-9]*$ ]]
for split in 0 "$ckpt"; do test "$(wc -l < "$out/validation/$split.jsonl")" -eq 400; done
test -s "$selection/index.json"
test -s "$out/checkpoints/global_step_$ckpt/data.pt"
test -s "$out/checkpoints/global_step_$ckpt/actor/optimizer/dist_ckpt/.metadata"
stage completed_policy_"$ckpt"
