#!/usr/bin/env bash
# No arguments run the pilot. --plan COUNT [--full|--reward-probe] only renders arguments.
set -eo pipefail
export PI_V8_PLAN_ONLY=0
if [[ "${1:-}" == --plan ]]; then
  [[ $# -ge 2 ]] || { echo "usage: --plan 12|16 [--full|--reward-probe]" >&2; exit 2; }
  export PI_V8_PLAN_ONLY=1 RUN_NAME=pi-v8-plan
  chips="$2"
  shift 2
fi
export PI_V8_REWARD_PROBE=0
case "$#:${1:-}" in
  0:) export PI_V8_FULL_EPOCH=0 TOTAL_TRAINING_STEPS=8 SAVE_FREQ=8 ;;
  1:--full) export PI_V8_FULL_EPOCH=1 TOTAL_TRAINING_STEPS=200 SAVE_FREQ="${SAVE_FREQ:-200}" ;;
  1:--reward-probe)
    export PI_V8_FULL_EPOCH=1 PI_V8_REWARD_PROBE=1 TOTAL_TRAINING_STEPS="${PI_V8_PROBE_BATCHES:-2}" SAVE_FREQ=-1
    [[ "$TOTAL_TRAINING_STEPS" == [12] ]] || { echo "Probe requires 1 or 2 batches" >&2; exit 2; }
    case "${PI_V8_PROBE_VALIDATION:-8}" in
      8|32) ;;
      *) echo "Probe requires 8 or 32 validation prompts" >&2; exit 2 ;;
    esac
    export PI_V8_EFFICIENCY="${PI_V8_EFFICIENCY:-on}"
    [[ -z "${PI_V8_RESUME_FROM:-}" ]] || { echo "Probe requires a fresh Step 15 start" >&2; exit 2; }
    ;;
  *) echo "usage: $0 [--plan 12|16] [--full|--reward-probe]" >&2; exit 2 ;;
esac
case "${PI_V8_EFFICIENCY:-off}/$PI_V8_FULL_EPOCH" in
  off/*|audit/1|on/1) ;;
  c-audit/1|c-on/1) [[ "$PI_V8_REWARD_PROBE" == 1 ]] || { echo "C requires --reward-probe" >&2; exit 2; } ;;
  *) echo "Invalid PI_V8_EFFICIENCY or incompatible run mode" >&2; exit 2 ;;
esac
echo "PI v8 efficiency=${PI_V8_EFFICIENCY:-off} probe=$PI_V8_REWARD_PROBE"
: "${RUN_NAME:?Supply a new run name}"
if [[ "$PI_V8_PLAN_ONLY" == 0 ]]; then
  cd /work
  [[ -s /model/model.safetensors.index.json && -s /bundle/train.parquet && -d /out ]]
  [[ ! -e /out/checkpoints && ! -e /out/rollouts ]]
  if [[ "$PI_V8_FULL_EPOCH" == 1 ]]; then
    # A rendered Hydra override alone does not prove the worker dataclass accepts it.
    python3 scripts/patch_verl_force_final_config.py --target /source/verl/workers/config/rollout.py
    grep -q 'pi_v8_generation_budget: int' /source/verl/workers/config/rollout.py || {
      echo "Update patch_verl_force_final_config.py before enabling the PI budget" >&2
      exit 2
    }
  fi
  # Both workers initialize from this read-only HF export. Only the actor resumes.
  python3 scripts/check_pi_v8_step15.py /model
  chips="$(python3 -c 'import torch, torch_npu; print(torch.npu.device_count())')"
fi
umask 077
export PROJECT_ROOT=/work VERL_ROOT=/source BUNDLE=/bundle MODEL_PATH=/model MEGATRON_BRIDGE_ROOT=/bridge OUTPUT_DIR=/out
export PYTHONPATH="/source:/work:/work/runtime:/bridge:/vllm:$PYTHONPATH"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HYDRA_FULL_ERROR=1
export PI_SINGLE_HOST=1 PI_V8_REWARD_MODE=strict PI_V8_TEMPERATURE=0.6
layout="${PI_V8_LAYOUT:-auto}"
if [[ "$layout" == auto ]]; then layout="split$chips"; fi
export TRAIN_NPUS=8 TRAIN_TP=4 TRAIN_PP=2 TRAIN_CP=1 ROLLOUT_TP="${PI_V8_ROLLOUT_TP:-4}" ROLLOUT_NNODES=1
export PI_V8_LAYOUT="$layout" PREWARM_GROUPS=0
# Match the previous 3:2 oversampling ratio. Set 8 for the original control.
export PI_V8_CANDIDATES="${PI_V8_CANDIDATES:-12}"
case "$PI_V8_CANDIDATES" in
  8|9|1[0-6]) ;;
  *) echo "PI_V8_CANDIDATES must be 8..16 (8 for the control)" >&2; exit 2 ;;
esac
# Let the runner size a full, worst-case group window from the token budget.
unset MAX_QUEUE_TOKENS
export ROLLOUT_MAX_SEQS=16 CONCURRENT_SAMPLES_PER_REPLICA=16 ROLLOUT_GPU_MEMORY_UTILIZATION=0.60
case "$layout/$chips" in
  split12/12) export ROLLOUT_NPUS=4 ;;
  split16/16) export ROLLOUT_NPUS=8 ;;
  shared16/16)
    # One training pool, zero standalone nodes. veRL reuses the actor workers.
    export TRAIN_NPUS=16 TRAIN_CP=2 ROLLOUT_NPUS=16 ROLLOUT_NNODES=0
    export ROLLOUT_GPU_MEMORY_UTILIZATION=0.45
    ;;
  *) echo "Invalid PI_V8_LAYOUT=$layout for $chips visible NPUs (expected split12/12, split16/16 or shared16/16)" >&2; exit 2 ;;
esac
case "$chips/$ROLLOUT_TP" in
  12/4|16/4|16/8) ;;
  *) echo "Unsupported PI_V8_ROLLOUT_TP for $chips NPUs" >&2; exit 2 ;;
esac
if [[ -n "${PI_V8_RESUME_FROM:-}" && "$PI_V8_FULL_EPOCH" != 1 ]]; then
  echo "Resuming a PI v8 checkpoint requires --full" >&2; exit 2
fi
export PI_V8_VAL_BATCH_SIZE="${PI_V8_VAL_BATCH_SIZE:-$((chips == 12 ? 16 : 32))}"
case "$chips/$PI_V8_VAL_BATCH_SIZE" in
  12/16|16/16|16/32) ;;
  *) echo "Invalid PI_V8_VAL_BATCH_SIZE for $chips NPUs" >&2; exit 2 ;;
esac
echo "PI v8 layout=$layout visible=$chips trainer=$TRAIN_NPUS standalone=$((ROLLOUT_NPUS * ROLLOUT_NNODES)) rollout_tp=$ROLLOUT_TP rollout_dp=$((ROLLOUT_NPUS / ROLLOUT_TP))"
export LEARNING_RATE=5e-8
export PI_AGENT_TOKENIZER_PATH=/model PI_AGENT_RUN_TAG="$RUN_NAME" PI_AGENT_SANDBOX_LOWER=/bundle/sandbox
export ENGINE_OPTIMIZER_OFFLOAD=false
export WEIGHT_BUCKET_MB=3072
export HCCL_EXEC_TIMEOUT=1200 HCCL_CONNECT_TIMEOUT=600 HCCL_OP_EXPANSION_MODE=AIV
export HCCL_IF_IP=127.0.0.1 HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1
export CUDA_DEVICE_MAX_CONNECTIONS=1 RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=1
export RAY_ADDRESS=127.0.0.1:26379
if [[ "$PI_V8_PLAN_ONLY" == 1 ]]; then
  export PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
else
  mkdir -p /workspace/grpo_run/pi_workspaces
  export TRANSFORMERS_VERBOSITY=error
  python3 scripts/patch_verl_megatron_dist_checkpoint_init.py --pageable-optimizer \
    --target /source/verl/workers/engine/megatron/transformer_impl.py
  python3 scripts/patch_verl_none_rollout_logprobs.py --agent-loop /source/verl/experimental/agent_loop/agent_loop.py --detach-utils /source/verl/experimental/fully_async_policy/detach_utils.py
  python3 scripts/patch_verl_canary_rollout_audit.py --trainer /source/verl/experimental/separation/ray_trainer.py \
    --pre-sync-trainer /source/verl/experimental/fully_async_policy/fully_async_trainer.py
  echo "starting isolated Ray"
  env -u RAY_ADDRESS ray start --head --node-ip-address=127.0.0.1 --port=26379 --num-cpus=100 \
   --resources='{"llin_trainer":1,"llin_rollout":1}' --object-store-memory=34359738368 --include-dashboard=false --disable-usage-stats
  python3 -c 'import ray,sys;ray.init(address="auto"); r=ray.cluster_resources();print(r);assert r.get("NPU")==int(sys.argv[1]) and len([n for n in ray.nodes() if n["Alive"]])==1' "$chips"
fi
echo "PI v8 KL reference=SFT-step15 path=/model forward_only=True param_offload=True loss=low_var_kl coef=0.001"
exec bash "$PROJECT_ROOT/scripts/run_pi_v8_grpo.sh" \
 actor_rollout_ref.actor.use_kl_loss=True \
 actor_rollout_ref.actor.kl_loss_coef=0.001 \
 actor_rollout_ref.actor.kl_loss_type=low_var_kl \
 actor_rollout_ref.ref.megatron.forward_only=True \
 actor_rollout_ref.ref.megatron.use_dist_checkpointing=False \
 ++actor_rollout_ref.ref.megatron.override_transformer_config.use_flash_attn=True \
 +actor_rollout_ref.actor.optim.override_optimizer_config.pin_cpu_params=False \
 +actor_rollout_ref.actor.optim.override_optimizer_config.pin_cpu_grads=False \
 actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=False \
 actor_rollout_ref.actor.megatron.use_dist_checkpointing=true \
 actor_rollout_ref.rollout.top_k=-1 \
 '+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_EXEC_TIMEOUT="1200"' \
 '+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_CONNECT_TIMEOUT="600"'
