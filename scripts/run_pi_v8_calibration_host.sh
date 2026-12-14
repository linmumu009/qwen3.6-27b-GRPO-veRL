#!/usr/bin/env bash
# Standalone TP4 inference on one host. Keep all existing model services intact.
set -Eeuo pipefail
umask 077
: "${CAL_ROOT:?Private experiment directory with work/ and results/}"
: "${BUNDLE:?Absolute train bundle path}"
: "${VERL_SOURCE:?Absolute source directory containing verl/}"
: "${BASE_HF:?Original HF base}"
: "${STEP15_HF:?HF export of SFT step 15}"
: "${CAL_IMAGE:?Pinned training image ID}"
wait_seconds=${WAIT_SECONDS:-0}
[[ "$wait_seconds" =~ ^[0-9]+$ && "$CAL_IMAGE" == sha256:* ]]
cd "$CAL_ROOT"
exec 9>calibration.lock
flock -n 9
stage() { echo "$1" > status; echo "$(date -Is) $1"; }
trap 'stage "failed_line_$LINENO"' ERR
[[ -s work/scripts/pi_v8_calibration.py && -s "$VERL_SOURCE/verl/experimental/agent_loop/tool_agent_loop.py" ]]
[[ -s "$BUNDLE/train.parquet" && -s results/plan.json && ! -f results/summary.json ]]
docker image inspect "$CAL_IMAGE" >/dev/null
for model in "$BASE_HF" "$STEP15_HF"; do
  [[ -s "$model/model.safetensors.index.json" && -s "$model/tokenizer.json" ]]
done
# HF re-serialization can change tokenizer.json. Both engines use the base
# tokenizer and the sampler verifies vocabulary and EOS parity before startup.
cmp "$BASE_HF/chat_template.jinja" "$STEP15_HF/chat_template.jinja"
# Only run if every physical chip is free. No process termination or port changes.
idle() {
  local id board chip
  for id in "$1" "$(($1+1))" "$(($1+2))" "$(($1+3))"; do
    read -r board chip < <(awk -v id="$id" '$4==id && $5=="Ascend910" {print $1,$2}' <<< "$mapping") || return 1
    npu-smi info -t proc-mem -i "$board" -c "$chip" | grep -q 'No process in device' || return 1
  done
}
common=(--rm --network none --security-opt no-new-privileges --cap-drop ALL
  -v "$CAL_ROOT/work:/work:ro" -v "$VERL_SOURCE:/source:ro"
  -v "$BUNDLE:/bundle:ro" -v "$CAL_ROOT/results:/results" -w /work
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
  -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro
  -e OMP_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1)
run_model() {
  local label=$1 hf=$2 start=$3 devices
  devices="$start,$((start+1)),$((start+2)),$((start+3))"
  idle "$start" || return 1
  echo "$(date -Is) $label TP4 devices $devices"
  docker run "${common[@]}" --runtime ascend --shm-size=48g --cpus=24 --memory=192g \
    -e ASCEND_VISIBLE_DEVICES="$devices" -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    -e HCCL_OP_EXPANSION_MODE=AIV -e GLOO_SOCKET_IFNAME=lo -e VLLM_HOST_IP=127.0.0.1 \
    -v "$hf:/model:ro" -v "$BASE_HF:/base:ro" "$CAL_IMAGE" bash -c '
      export PYTHONPATH="/work:/source:/vllm:$PYTHONPATH"
      exec python3 -Bu scripts/pi_v8_calibration.py sample --model "$1" --model-path /model \
        --tokenizer-path /base --bundle /bundle --output /results' bash "$label" >"$label.log" 2>&1
}
mapping=$(npu-smi info -m)
deadline=$((SECONDS+wait_seconds))
stage waiting_for_idle_tp4
while true; do
  available=()
  for first in 8 12 0 4; do
    if idle "$first"; then available+=("$first"); fi
  done
  [[ ! -e HOLD ]] || { stage held; exit 0; }
  if (( ${#available[@]} )); then
    sleep 30
    if idle "${available[0]}"; then break; fi
  fi
  if (( SECONDS >= deadline )); then stage no_idle_tp4; exit 3; fi
  sleep 60
done
[[ ! -e HOLD ]] || { stage held; exit 0; }
stage sampling
if (( ${#available[@]} >= 2 )) && idle "${available[1]}"; then
  run_model base "$BASE_HF" "${available[0]}" &
  base_pid=$!
  run_model step15 "$STEP15_HF" "${available[1]}" &
  step_pid=$!
  rc=0
  wait "$base_pid" || rc=1
  wait "$step_pid" || rc=1
  (( rc == 0 ))
else
  run_model base "$BASE_HF" "${available[0]}"
  stage waiting_for_release
  for attempt in {1..30}; do
    if idle "${available[0]}"; then break; fi
    sleep 3
  done
  stage sampling_step15
  run_model step15 "$STEP15_HF" "${available[0]}"
fi
stage verifying_pairs
docker run "${common[@]}" --runtime runc -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -e PYTHONPATH=/work:/source --entrypoint python3 "$CAL_IMAGE" -B scripts/pi_v8_calibration.py \
  report --bundle /bundle --output /results
stage complete
