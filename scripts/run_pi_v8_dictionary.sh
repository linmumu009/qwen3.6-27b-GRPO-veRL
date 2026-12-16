#!/usr/bin/env bash
# One TP4 replica per checkpoint. Reverse the order to reduce time-of-day bias.
set -Eeuo pipefail
umask 077
: "${EVAL_ROOT:?Private experiment directory containing work/ and results/}"
: "${BASE_HF:?Base model}" "${STEP15_HF:?SFT checkpoint}" "${GRPO8_HF:?GRPO checkpoint}"
: "${BUNDLE:?Frozen PI bundle}" "${VERL_SOURCE:?veRL source}" "${CAL_IMAGE:?Pinned Docker image}"
cd "$EVAL_ROOT"
exec 9>eval.lock
flock -n 9
test ! -e results/summary.json
stage(){ echo "$(date -Is) $*" | tee eval.status; }
trap 'stage failed_line_$LINENO' ERR
stage preflight
common=(--rm --network none --security-opt no-new-privileges --cap-drop ALL
  --hostname pi-eval --add-host pi-eval:127.0.0.1 -v "$PWD/work:/work:ro"
  -v "$BUNDLE:/bundle:ro" -v "$VERL_SOURCE:/source:ro" -v "$PWD/results:/results" -w /work
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
  -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro
  -e OMP_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1)
cpu() {
  docker run "${common[@]}" --runtime runc -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e PYTHONPATH=/work:/source --entrypoint python3 "$CAL_IMAGE" -B scripts/eval_pi_v8_dictionary.py \
    "$1" --bundle /bundle --output /results
}
cpu plan
mapping=$(npu-smi info -m)
idle() {
  local id board chip
  for ((id=$1;id<$1+4;id++)); do
    read -r board chip < <(awk -v id="$id" '$4==id && $5=="Ascend910" {print $1,$2}' <<< "$mapping") || return 1
    npu-smi info -t proc-mem -i "$board" -c "$chip" | grep -q 'No process in device' || return 1
  done
}
worker() {
  local label=$1 model=$2 start=$3 arm=$4 devices deadline=$((SECONDS+3600))
  local stamp
  stamp=$(date +%s)
  devices="$start,$((start+1)),$((start+2)),$((start+3))"
  if [[ $label == grpo8 ]]; then
    until [[ -s "$model/llin_export_manifest.json" ]]; do
      ((SECONDS < deadline)) || return 1
      sleep 15
    done
  fi
  if [[ $label != base ]]; then
    python3 - "$model" "$label" <<'PY'
from pathlib import Path
import json, sys
manifest = json.loads((Path(sys.argv[1])/'llin_export_manifest.json').read_text())
expected = 'global_step_8' if sys.argv[2]=='grpo8' else 'global_step_15'
v = manifest['verification']
if not (v['valid'] and v['language_layer_ids']==list(range(64))
        and expected in Path(manifest['actor_checkpoint']).parts):
    raise SystemExit("HF manifest mismatch")
PY
  fi
  cmp "$BASE_HF/chat_template.jinja" "$model/chat_template.jinja"
  test -s "$model/model.safetensors.index.json"
  while true; do
    if idle "$start"; then sleep 5; if idle "$start"; then break; fi; fi
    ((SECONDS < deadline)) || return 1
    sleep 30
  done
  echo "$(date -Is) $label $arm devices=$devices"
  docker run "${common[@]}" --runtime ascend --shm-size=48g --cpus=24 --memory=192g \
    --name "pi-dict-$label-$arm-$stamp" -e ASCEND_VISIBLE_DEVICES="$devices" \
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e HCCL_OP_EXPANSION_MODE=AIV \
    -e GLOO_SOCKET_IFNAME=lo -e VLLM_HOST_IP=127.0.0.1 \
    -v "$model:/model:ro" -v "$BASE_HF:/base:ro" "$CAL_IMAGE" bash -c '
      export PYTHONPATH="/work:/source:/vllm:$PYTHONPATH"
      exec python3 -Bu scripts/eval_pi_v8_dictionary.py sample --arm "$2" --model "$1" --model-path /model \
        --tokenizer-path /base --bundle /bundle --output /results' bash "$label" "$arm" >"$label-$arm-$stamp.log" 2>&1
  echo "$(date -Is) $label $arm finished"
}
sequence() {
  local arm
  for arm in "$4" "$5"; do
    worker "$1" "$2" "$3" "$arm"
  done
}
stage sampling
sequence step15 "$STEP15_HF" 0 original guided & p1=$!
sequence grpo8 "$GRPO8_HF" 8 guided original & p2=$!
rc=0
for pid in "$p1" "$p2"; do wait "$pid" || rc=1; done
((rc == 0))
stage checking
cpu report
stage completed
