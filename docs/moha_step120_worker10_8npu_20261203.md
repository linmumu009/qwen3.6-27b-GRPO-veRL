# 魔哈 10 号机 8 卡推理部署记录

2026-12-03 · 基地集群 · 顺丰工作空间

目标是在 10 号机部署 `shun-feng/qwen3-6-27b-step120-opensource`，使用 `llin` 目录和 8 张昇腾卡。实例名和 API 模型名均拟用 `logistics-llm-step120-8npu`。

## 1. 核对节点和磁盘（已完成）

在「工作台 → 开发服务 → `worker10-cpu` → 概览 → 容器组列表」确认运行节点为 `jz-myai-prod-worker-10`。该开发服务的节点选择器为 `sf=worker10`。在容器组行的「更多操作 → 终端」执行以下检查。

```bash
findmnt -n -o TARGET,SOURCE -T /workspace/mnt03
df -h /workspace/mnt03
ls -ld /workspace/mnt03/llin
git lfs version
```

终端显示 `/workspace/mnt03` 单独挂载到 `/dev/nvme1n1`，可用约 3.3 TiB。`llin` 目录最初不存在，容器也未预装 Git LFS。`simple-service v1.0.1` 的默认 Values 将宿主机 `/mnt03` 挂到容器的 `/workspace/mnt03`，模型与缓存因此可以放到同一节点的这块盘上。

## 2. 准备 llin 目录和 Git LFS（已完成）

```bash
base=/workspace/mnt03/llin
mkdir -p "$base/models" "$base/cache/logistics-llm-step120-8npu" \
  "$base/tools/git-lfs" "$base/logs"
(
  cd "$base/tools/git-lfs" || exit
  apt-get download git-lfs || exit
  for pkg in git-lfs_*.deb; do
    dpkg-deb -x "$pkg" . || exit
  done
  ./usr/bin/git-lfs version
)
test -w "$base/cache/logistics-llm-step120-8npu"
```

已验证目录创建、缓存目录写权限和临时 Git LFS 3.0.2 (ARM64)。工具解包到 `llin/tools/git-lfs`，系统环境和 Git 全局配置无需改动。

## 3. 从魔哈拉取并校验模型（待下载认证）

在模型仓库的「下载模型 → Git」复制普通 `git clone` 中的仓库 URL。从 10 号机发起匿名 `git ls-remote` 时，仓库要求认证。首次交互认证失败后，Git 服务明确提示已停用账号密码，须使用用户访问令牌。

在「个人设置 → 访问密钥」取得现有用户令牌。终端出现 `Username` 时输入魔哈用户名，出现 `Password` 时粘贴令牌。如果 LFS 拉取另外提示认证，使用同样的用户名和令牌。通过终端的交互提示提供凭据。

```bash
base=/workspace/mnt03/llin
export PATH="$base/tools/git-lfs/usr/bin:$PATH"
repo='<从魔哈下载模型面板复制 Git 仓库 URL>'
model="$base/models/qwen3-6-27b-step120-opensource"

GIT_LFS_SKIP_SMUDGE=1 git -c credential.helper= clone \
  --branch main --single-branch "$repo" "$model" &&
  git -C "$model" -c credential.helper= lfs pull
```

如果 Git 元数据已克隆、权重下载中断，进入原目录继续执行 `git lfs pull`。模型页面显示约 52.63 GiB。完成后检查目录结构、分片数量和 LFS 文件完整性，并记下实际提交。

```bash
test -s "$model/config.json" && test -s "$model/model.safetensors.index.json" &&
  git -C "$model" rev-parse HEAD &&
  git -C "$model" lfs ls-files |
    awk '$2 == "*" && $3 ~ /\.safetensors$/ { n++ } END { print n + 0; exit(n != 15) }'
git -C "$model" lfs fsck --objects HEAD
```

## 4. 填写 8 卡应用实例（草稿已准备，待提交）

从「应用实例 → 创建应用实例 → `shun-feng/simple-service`」进入，选择 Chart `v1.0.1` 并打开「部署」。在资源规格列表第 2 页选 `Ascend910 * 8 . 300CPU . 400Gi . 顺丰`，该规格的加速卡节点标签为 `accelerator-type=module-a3-16`。再加节点选择器 `sf=worker10`。平台配额与节点实际可用卡数需分别核对，提交后以调度事件为准。

| 字段 | 草稿值 |
|---|---|
| 名称 / ID | `logistics-llm-step120-8npu` |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.30.0-a3` |
| 暴露方式 | `ClusterIP`，先通过集群内地址验收 |
| 服务端口 | `8011`，与 `HOST_PORT` 一致 |
| `MODEL_DIR` | `/workspace/mnt03/llin/models/qwen3-6-27b-step120-opensource` |
| `CACHE_DIR` | `/workspace/mnt03/llin/cache/logistics-llm-step120-8npu` |
| `SERVED_MODEL_NAME` | `logistics-llm-step120-8npu` |
| `BIND_HOST` / `HOST_PORT` | `0.0.0.0` / `8011` |
| `TENSOR_PARALLEL_SIZE` / `DATA_PARALLEL_SIZE` | `8` / `1`，单个实例横跨 8 张卡 |
| `MAX_MODEL_LEN` / `MAX_NUM_SEQS` | `128000` / `32` |
| `MAX_NUM_BATCHED_TOKENS` / `GPU_MEMORY_UTILIZATION` | `8096` / `0.95` |
| `VLLM_API_KEY` | 提交前单独配置本实例专用密钥 |

「启动命令」按顺序填入 `/bin/bash`、`-c` 和下面整段内容。启动配置沿用现网的 vLLM Ascend 参数，将可见设备扩为 8 张，并显式启用服务鉴权。此模型与镜像组合的 TP8 启动结果需以部署日志确认。

```bash
set -e
test -n "$VLLM_API_KEY"
test -f "$MODEL_DIR/config.json"
export HF_HOME="$CACHE_DIR/huggingface" VLLM_CACHE_ROOT="$CACHE_DIR/vllm"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True OMP_PROC_BIND=false OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=1
exec vllm serve "$MODEL_DIR" \
  --served-model-name "$SERVED_MODEL_NAME" --host "$BIND_HOST" --port "$HOST_PORT" \
  --api-key "$VLLM_API_KEY" \
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --data-parallel-size "$DATA_PARALLEL_SIZE" \
  --dtype bfloat16 --seed 1024 --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --enable-prefix-caching \
  --mamba-cache-mode align --no-async-scheduling \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"rejection_sample_method":"standard"}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --trust-remote-code
```

## 5. 提交与验收（待执行）

1. 权重校验通过并设置独立 API Key 后提交新实例。到「概览」核对 8 卡规格、`jz-myai-prod-worker-10` 和容器状态。若保持 `Pending`，查看「事件」中的 8 卡配额、节点资源及标签匹配结果。
2. 从「日志」确认模型载入、TP8 工作进程和 `8011` 监听就绪。若启动失败，先定位首个模型文件、昇腾通信或推理参数错误。
3. 从新实例「概览 → 访问地址」复制实际集群内地址。在开发容器中用新密钥请求 `/v1/models`，检查返回 `logistics-llm-step120-8npu`。再请求 `/v1/chat/completions`，记录 HTTP 状态、模型别名和是否返回正常正文。
4. 若要评估 8 卡是否改善旧实例的体验，用相同提示、输入长度和并发对照首字延迟、总耗时及吞吐。健康检查和一次成功对话只能验证服务可用。

截至本记录更新，已准备挂载目录、Git LFS 和 8 卡配置草稿。模型仓库认证尚待完成，实例尚未提交，推理接口尚未验证。
