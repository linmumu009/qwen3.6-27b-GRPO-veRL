#!/usr/bin/env bash
set -Eeuo pipefail

CODE_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-/workspace/llin-verl-grpo}
BRIDGE_ROOT=${MEGATRON_BRIDGE_ROOT:-$PROJECT_ROOT/reference/Megatron-Bridge-de93536e/src}
BASE=${BASE_MODEL_PATH:?Set the original Qwen3.6-27B Hugging Face model path}
RUN=${RUN_DIR:?Set a new absolute run directory}
TRAIN=${TRAIN_FILE:?Set the filtered 60-trajectory Parquet path}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:?Select eight idle NPU devices}
MAX_LENGTH=16384
TRAIN_ROWS=60
BATCH_SIZE=4
STEPS_PER_EPOCH=$((TRAIN_ROWS / BATCH_SIZE))
EPOCHS=${SFT_EPOCHS:-1}
SAVE_OPTIMIZER_STATE=${SAVE_OPTIMIZER_STATE:-false}
if [[ ! "$EPOCHS" =~ ^[1-9][0-9]*$ ]]; then
  printf 'SFT_EPOCHS must be a positive integer.\n' >&2
  exit 2
fi
STEPS=$((EPOCHS * STEPS_PER_EPOCH))
case "$SAVE_OPTIMIZER_STATE" in
  true) SAVE_CONTENTS='[model,optimizer,extra]' ;;
  false) SAVE_CONTENTS='[model,extra]' ;;
  *) printf 'SAVE_OPTIMIZER_STATE must be true or false.\n' >&2; exit 2 ;;
esac
ENABLE_THINKING=${ENABLE_THINKING:-false}
EXPECTED_LOSS_TOKENS=${EXPECTED_ASSISTANT_LOSS_TOKENS:-84766}
EXPECTED_SEQUENCE_TOKENS=${EXPECTED_MAX_SEQUENCE_TOKENS:-13424}
gate_thinking=()
train_thinking=()
if [[ "$ENABLE_THINKING" == true ]]; then
  gate_thinking+=(--enable-thinking)
  train_thinking+=(++data.apply_chat_template_kwargs.preserve_thinking=true)
fi

[[ -f "$BASE/model.safetensors.index.json" && -f "$TRAIN" && -d "$BRIDGE_ROOT/megatron/bridge" ]]
mkdir -p "$RUN"
if [[ -e "$RUN/launch_started" ]]; then
  printf 'Run already started at %s\n' "$RUN" >&2
  exit 2
fi
(set -o noclobber; date -Is > "$RUN/launch_started")
trap 'printf "failed at line %s\n" "$LINENO" > "$RUN/status.txt"' ERR
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="$CODE_ROOT:$BRIDGE_ROOT:$PROJECT_ROOT/runtime:/verl:$PROJECT_ROOT:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 HYDRA_FULL_ERROR=1
export HCCL_CONNECT_TIMEOUT=1800 HCCL_EXEC_TIMEOUT=1800
export HCCL_HOST_SOCKET_PORT_RANGE=41700-41799 HCCL_NPU_SOCKET_PORT_RANGE=42700-42799

printf 'checking_data\n' > "$RUN/status.txt"
python3 "$CODE_ROOT/scripts/check_repair_sft_dataset.py" \
  --train-file "$TRAIN" --model-path "$BASE" --max-length "$MAX_LENGTH" \
  --mask-empty-thinking --output "$RUN/tokenization_gate.json" --quiet "${gate_thinking[@]}"
python3 - "$RUN/tokenization_gate.json" "$EXPECTED_LOSS_TOKENS" "$EXPECTED_SEQUENCE_TOKENS" "$TRAIN_ROWS" <<'PY'
import json
from pathlib import Path
import sys

import torch
import torch_npu

gate = json.loads(Path(sys.argv[1]).read_text())
assert gate["rows"] == int(sys.argv[4]) and gate["all_rows_mask_non_assistant_context"]
assert len(gate["samples"]) == int(sys.argv[4])
assert sum(sample["assistant_loss_tokens"] for sample in gate["samples"]) == int(sys.argv[2])
assert max(sample["total_tokens"] for sample in gate["samples"]) == int(sys.argv[3])
assert torch.npu.device_count() == 8
print(f"Server gate passed, {gate['rows']} trajectories and {torch.npu.device_count()} visible NPU devices.")
PY

printf 'base=%s\ntrain=%s\ndevices=%s\nepochs=%s\nsteps=%s\nsteps_per_epoch=%s\nsave_contents=%s\n' \
  "$BASE" "$TRAIN" "$ASCEND_RT_VISIBLE_DEVICES" "$EPOCHS" "$STEPS" "$STEPS_PER_EPOCH" "$SAVE_CONTENTS" > "$RUN/inputs.txt"
sha256sum "$BASE/config.json" "$BASE/model.safetensors.index.json" "$TRAIN" >> "$RUN/inputs.txt"
printf 'training\n' > "$RUN/status.txt"
torchrun --standalone --nnodes=1 --nproc_per_node=8 "$CODE_ROOT/scripts/run_short_trajectory_sft_trainer.py" \
  "data.train_files=$TRAIN" data.val_files=null data.messages_key=messages data.tools_key=tools \
  "data.enable_thinking_default=$ENABLE_THINKING" "${train_thinking[@]}" \
  data.pad_mode=no_padding data.truncation=error \
  "data.train_batch_size=$BATCH_SIZE" data.micro_batch_size_per_gpu=1 data.use_dynamic_bsz=false \
  "data.max_length=$MAX_LENGTH" "data.max_token_len_per_gpu=$MAX_LENGTH" data.num_workers=0 \
  "data.custom_cls.path=$CODE_ROOT/scripts/qwen36_assistant_mask_sft_dataset.py" \
  data.custom_cls.name=Qwen36ToolTrajectorySFTDataset \
  model=hf_model "model.path=$BASE" model.trust_remote_code=true model.use_remove_padding=false model.lora_rank=0 \
  model.mtp.enable=false model.mtp.enable_train=false model.mtp.enable_rollout=false \
  optim=megatron optim.lr=1e-6 optim.weight_decay=0 optim.clip_grad=1.0 optim.lr_warmup_steps_ratio=0 \
  +optim.override_optimizer_config.optimizer_cpu_offload=true \
  +optim.override_optimizer_config.optimizer_offload_fraction=1.0 \
  +optim.override_optimizer_config.pin_cpu_params=false \
  +optim.override_optimizer_config.pin_cpu_grads=false \
  engine=megatron engine.dtype=bfloat16 engine.seed=1024 \
  engine.tensor_model_parallel_size=4 engine.pipeline_model_parallel_size=2 engine.context_parallel_size=1 \
  engine.use_mbridge=true engine.vanilla_mbridge=false engine.use_remove_padding=false \
  engine.use_distributed_optimizer=true engine.use_dist_checkpointing=true engine.dist_checkpointing_path=null \
  ++engine.override_transformer_config.attention_backend=auto \
  ++engine.override_transformer_config.recompute_method=uniform \
  ++engine.override_transformer_config.recompute_granularity=full \
  ++engine.override_transformer_config.recompute_num_layers=1 \
  ++engine.override_transformer_config.use_flash_attn=true \
  ++engine.override_transformer_config.sequence_parallel=true \
  'checkpoint.load_contents=[]' "checkpoint.save_contents=$SAVE_CONTENTS" \
  "trainer.default_local_dir=$RUN/checkpoints" trainer.project_name=llin-qwen36-short-tool-sft \
  "trainer.experiment_name=$(basename "$RUN")" 'trainer.logger=["console"]' \
  "trainer.total_epochs=$EPOCHS" "trainer.total_training_steps=$STEPS" "trainer.save_freq=$STEPS_PER_EPOCH" \
  "trainer.max_ckpt_to_keep=$EPOCHS" \
  trainer.test_freq=-1 trainer.resume_mode=disable trainer.device=npu trainer.nnodes=1 trainer.n_gpus_per_node=8
# HF streaming from multiple pipeline stages can overwrite shards. Retain
# the complete native checkpoint and use the strict CPU exporter for serving.
for ((step=STEPS_PER_EPOCH; step<=STEPS; step+=STEPS_PER_EPOCH)); do
  checkpoint="$RUN/checkpoints/global_step_$step"
  test -s "$checkpoint/model/dist_ckpt/.metadata"
  if [[ "$SAVE_OPTIMIZER_STATE" == true ]]; then
    test -s "$checkpoint/optimizer/dist_ckpt/.metadata"
  fi
done
printf 'training_complete\n' > "$RUN/status.txt"
