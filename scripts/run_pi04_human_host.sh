#!/usr/bin/env bash
# Start in a fresh, private run directory on huawei-05 with the sampler beside this file.
set -Eeuo pipefail
umask 077
root=$PWD
prior=$1
model=$2
image=$3
original=${4:-}
temperature=${PI04_TEMPERATURE:-0.6}
seed_base=${PI04_SEED_BASE:-20261229}
mode=()
audit_mount=()
name=$(basename "$root")
[[ "$name" =~ ^pi04-sft15-800x32-[0-9]{8}-[0-9]{2}$ && "$image" == sha256:* ]]
exec 9>"$root/collector.lock"
flock -n 9
stage(){ echo "$(date -Is) $*" | tee status; }
trap 'stage failure_line_$LINENO' ERR
stage preflight
test ! -e results/summary.json
test -s "$prior/r4/source/verl/experimental/agent_loop/tool_agent_loop.py"
test -s "$prior/work/llin_verl/pi_agent_loop.py"
test -s "$model/tokenizer.json"
[[ "$(npu-smi info | grep -c 'No running processes found in NPU')" -eq 8 ]]
test "$(df -BG --output=avail . | tail -1 | tr -dc 0-9)" -gt 50
mkdir -p results logs
if [[ ! -f model_check.log ]] || ! grep -q 'Verified frozen SFT Step 15 reference, weights digest db450f0fbca9315c3bff34efd56da38992cbaee36be32ae496310957f7b1fe7a' model_check.log; then
  python3 -B "$prior/work/scripts/check_pi_v8_step15.py" "$model" | tee model_check.log
fi
sha256sum sample_pi04_human.py "$prior/work/llin_verl/pi_agent_loop.py" \
 "$prior/work/llin_verl/pi_workspace_tools.py" "$model/tokenizer.json" \
 "$model/chat_template.jinja" "$prior/bundle/"pi_* > inputs.new
echo "$model $image" >> inputs.new
if [[ "$temperature" != 0.6 || "$seed_base" != 20261229 ]]; then
  printf 'PI04_TEMPERATURE=%s PI04_SEED_BASE=%s\n' "$temperature" "$seed_base" >> inputs.new
fi
echo "$(date -Is) sampling temperature=$temperature seed_base=$seed_base"
if [[ -n "$original" ]]; then
  [[ "$(realpath "$original")" != "$(realpath "$root")" ]]
  grep -q ' completed_800x32$' "$original/status"
  cmp <(tail -n +2 inputs.new) <(tail -n +2 "$original/inputs.lock")
  mode=(--refill)
  audit_mount=(-v "$original/results:/original:ro")
  sha256sum "$original/results/review_index.jsonl" >> inputs.new
fi
if [[ -s inputs.lock ]]; then cmp inputs.new inputs.lock; else cp inputs.new inputs.lock; fi
common=(--rm --network none --cap-drop ALL --security-opt no-new-privileges --ulimit core=0
 -e PI04_TEMPERATURE="$temperature" -e PI04_SEED_BASE="$seed_base"
 -v "$root/sample_pi04_human.py:/collect.py:ro" -v "$root/results:/results"
 -v "$prior/bundle/train.parquet:/bundle/train.parquet:ro"
 -v "$prior/bundle/pi_workspace_tools.yaml:/bundle/pi_workspace_tools.yaml:ro"
 -v "$prior/bundle/pi_tool_schema.json:/bundle/pi_tool_schema.json:ro"
 -v "$prior/bundle/sandbox:/bundle/sandbox:ro" -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1)
audit(){
  docker run "${common[@]}" --runtime runc --cpus=16 --memory=32g \
    "${audit_mount[@]}" -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 --entrypoint python3 "$image" \
    -Bu /collect.py "$1" "${mode[@]}"
}
audit check
[[ "$(npu-smi info | grep -c 'No running processes found in NPU')" -eq 8 ]]
stage starting
run_replica(){
  local i=$1 seq=$2 attempt=$3 first=$((4*$1)) chips
  chips="$first,$((first+1)),$((first+2)),$((first+3))"
  echo "$(date -Is) replica $i attempt $attempt chips $chips concurrency $seq"
  docker run --name "$name-dp$i" "${common[@]}" --runtime ascend --shm-size=64g \
    --memory=280g --cpus=64 --tmpfs /workspace/grpo_run/pi_workspaces:rw,nosuid,nodev,size=24g \
    -e ASCEND_VISIBLE_DEVICES="$chips" -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    -e VLLM_ASCEND_ENABLE_NZ=0 -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_IF_IP=127.0.0.1 \
    -e HCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo -e VLLM_HOST_IP=127.0.0.1 \
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e PI_AGENT_TOKENIZER_PATH=/model \
    -e PI_AGENT_SANDBOX_LOWER=/bundle/sandbox -e PI_AGENT_RUN_TAG="$name-dp$i" \
    -v "$prior/work:/work:ro" -v "$prior/r4/source:/source:ro" -v "$model:/model:ro" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /etc/hccn.conf:/etc/hccn.conf:ro \
    -w /work "$image" bash -ec 'export PYTHONPATH="/work:/source:/work/runtime:/vllm:$PYTHONPATH"
    exec python3 -Bu /collect.py sample --replica "$1" --concurrency "$2" "${@:3}"' bash "$i" "$seq" "${mode[@]}" \
    >"logs/dp$i-$stamp-$attempt.log" 2>&1
}
worker(){
  local i=$1 attempt=0 seq=${PI04_CONCURRENCY:-128}
  while ((attempt < 3)); do
    if run_replica "$i" "$seq" "$attempt"; then return 0; fi
    if grep -Eiq 'out of memory|no available memory|alloc failed' "logs/dp$i-$stamp-$attempt.log"; then
      if ((seq > 64)); then seq=64; else seq=32; fi
    elif ! grep -Eiq 'get_arch|Device is busy|HCCL.*timeout|EngineDeadError' "logs/dp$i-$stamp-$attempt.log"; then
      return 1
    fi
    attempt=$((attempt+1))
    sleep 15
  done
  return 1
}
stamp=$(date +%Y%m%d-%H%M%S)
pids=()
for i in 0 1 2 3; do
  worker "$i" &
  pids+=("$!")
  sleep 3
done
stage collecting
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=$((failed+1)); done
stage checking_records workers_failed="$failed"
audit export
stage completed_800x32
