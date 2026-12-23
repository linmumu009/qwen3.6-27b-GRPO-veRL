#!/usr/bin/env bash
# Use the same PI workspace and Qwen tool interface as the short-trajectory SFT.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/workspace/llin-verl-grpo}"
VERL_ROOT="${VERL_ROOT:-/verl}"
BUNDLE="${BUNDLE:-${PROJECT_ROOT}/outputs/pi-v8-grpo-20261214}"
export PROJECT_ROOT VERL_ROOT
export PI_AGENT_SANDBOX_LOWER="${BUNDLE}/sandbox"
export RESPONSES_PER_GROUP=8 GROUPS_PER_STEP=4
# Only physical training candidates expand. The GRPO group and validation n stay fixed.
export FASTEST_K="${RESPONSES_PER_GROUP}" OVERSAMPLE_CANDIDATES="${PI_V8_CANDIDATES:-$RESPONSES_PER_GROUP}"
case "${PI_V8_REWARD_MODE:-strict}" in
  strict) reward_fn=compute_score ;;
  round_cost) reward_fn=compute_score_with_round_cost ;;
  *) echo "PI_V8_REWARD_MODE must be strict or round_cost" >&2; exit 2 ;;
esac
export MAX_PARALLEL_TOOL_CALLS=15 STALENESS_THRESHOLD=0
temperature="${PI_V8_TEMPERATURE:-1.0}"
plan="${PI_V8_PLAN_ONLY:-0}"
if [[ "$plan" != 1 ]]; then
  python3 -c 'import math, sys
t = float(sys.argv[1])
if not math.isfinite(t) or t <= 0:
    sys.exit("PI_V8_TEMPERATURE must be positive and finite")' "$temperature"
  python3 "${PROJECT_ROOT}/scripts/check_pi_v8_grpo.py" --bundle "${BUNDLE}"
fi
printf 'groups=%s samples=%s fastest_k=%s candidates=%s parallel_calls=%s reward=%s\n' \
  "$GROUPS_PER_STEP" "$RESPONSES_PER_GROUP" "$FASTEST_K" "$OVERSAMPLE_CANDIDATES" \
  "$MAX_PARALLEL_TOOL_CALLS" "$reward_fn"
if [[ "${1:-}" == "--check" ]]; then exit 0; fi
: "${MODEL_PATH:?Set MODEL_PATH to the selected HF export}"
: "${RUN_NAME:?Set an unused RUN_NAME}"
: "${TOTAL_TRAINING_STEPS:?Specify the nominal step budget}"
[[ "$plan" == 1 || ( -s "${MODEL_PATH}/model.safetensors.index.json" && -s "${MODEL_PATH}/tokenizer.json" ) ]]
[[ "${TOTAL_TRAINING_STEPS}" =~ ^[1-9][0-9]*$ ]]
export MODEL_PATH RUN_NAME TOTAL_TRAINING_STEPS
export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/runs/${RUN_NAME}}"
export PI_AGENT_TOKENIZER_PATH="${MODEL_PATH}"
export PI_AGENT_RUN_TAG="${RUN_NAME}"
export DATA_FILE="${BUNDLE}/train.parquet"
val_file="${BUNDLE}/validation.parquet"
validation=(trainer.val_before_train=false trainer.test_freq=-1)
resume=(trainer.resume_mode=disable)
if [[ "${PI_V8_FULL_EPOCH:-0}" == 1 ]]; then
  if [[ "${PI_V8_REWARD_PROBE:-0}" == 1 ]]; then
    [[ "$TOTAL_TRAINING_STEPS" == [12] && "$SAVE_FREQ" == -1 && -z "${PI_V8_RESUME_FROM:-}" ]]
  else
    [[ "$TOTAL_TRAINING_STEPS" == 200 ]] || { echo "Full v8 run requires 200 batches" >&2; exit 2; }
  fi
  resume_check=()
  if [[ -n "${PI_V8_RESUME_FROM:-}" ]]; then
    PI_V8_RESUME_FROM="${PI_V8_RESUME_FROM%/}"
    resume_check=(--resume-from "$PI_V8_RESUME_FROM")
    resume=(trainer.resume_mode=resume_path trainer.resume_from_path="$PI_V8_RESUME_FROM"
      trainer.del_local_ckpt_after_load=false)
  fi
  if [[ "$plan" != 1 ]]; then
    python3 "${PROJECT_ROOT}/scripts/prepare_pi_v8_epoch.py" \
      --bundle "$BUNDLE" --out "$OUTPUT_DIR/inputs" \
      --change-pp "${PI_V8_CHANGE_PP:-8}" --keep-changes "${PI_V8_KEEP_CHANGES:-3}" \
      "${resume_check[@]}" \
      --trainer "${VERL_ROOT}/verl/experimental/fully_async_policy/fully_async_trainer.py"
  fi
  export DATA_FILE="$OUTPUT_DIR/inputs/train.parquet"
  val_file="$OUTPUT_DIR/inputs/validation.parquet"
  validation=(trainer.val_before_train=true trainer.test_freq=10
    trainer.validation_data_dir="$OUTPUT_DIR/validation" data.val_batch_size="${PI_V8_VAL_BATCH_SIZE:-16}" data.val_max_samples=-1
    actor_rollout_ref.rollout.val_kwargs.n=1 actor_rollout_ref.rollout.val_kwargs.do_sample=true
    actor_rollout_ref.rollout.val_kwargs.temperature="$temperature"
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 actor_rollout_ref.rollout.val_kwargs.top_k=-1)
  if [[ "${PI_V8_REWARD_PROBE:-0}" == 1 ]]; then
    validation+=(data.val_max_samples="${PI_V8_PROBE_VALIDATION:-8}" data.val_batch_size="${PI_V8_PROBE_VALIDATION:-8}")
  fi
fi
export TOTAL_ROLLOUT_GROUPS="$((TOTAL_TRAINING_STEPS * GROUPS_PER_STEP))"
export MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-13}" MAX_USER_TURNS="${MAX_USER_TURNS:-12}"
export ROLLOUT_TP="${ROLLOUT_TP:-4}" SAVE_FREQ="${SAVE_FREQ:-$TOTAL_TRAINING_STEPS}"
if [[ "$plan" != 1 ]]; then
  python3 "${PROJECT_ROOT}/scripts/patch_verl_grpo_strict_variance_gate.py" \
    --trainer "${VERL_ROOT}/verl/experimental/separation/ray_trainer.py" \
    --fully-async-trainer "${VERL_ROOT}/verl/experimental/fully_async_policy/fully_async_trainer.py"
fi
bash "${PROJECT_ROOT}/scripts/run_pi_grpo_fully_async_tp4_pp2_cp2.sh" \
  data.val_files="$val_file" data.shuffle=true data.seed=20261214 \
  ++data.apply_chat_template_kwargs.enable_thinking=true \
  ++data.apply_chat_template_kwargs.preserve_thinking=true \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="${BUNDLE}/pi_workspace_tools.yaml" \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${PROJECT_ROOT}/configs/pi_agent_loops.yaml" \
  actor_rollout_ref.rollout.agent.default_agent_loop=pi_agent \
  actor_rollout_ref.rollout.temperature="${temperature}" actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.actor.optim.lr="${LEARNING_RATE:-5e-8}" \
  reward.custom_reward_function.path="${PROJECT_ROOT}/llin_verl/pi_v8_reward.py" \
  reward.custom_reward_function.name="${reward_fn}" \
  "${resume[@]}" "${validation[@]}" \
  trainer.max_actor_ckpt_to_keep=2 \
  'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]' "$@"
