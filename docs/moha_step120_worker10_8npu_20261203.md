# 魔哈 10 号机 8 卡推理部署记录

2026-12-03 · 基地集群 · 顺丰工作空间

10 号机的 8 卡服务现由魔哈「推理服务」运行，显示名和 API 模型名均为 `logistics-llm`，实例 ID 为 `logistics-llm-inference`。模型为 `shun-feng/qwen3-6-27b-step120-opensource`，权重位于 `llin` 目录。当前部署及验收见[第 17 节](#17-迁移到魔哈推理服务)，第 1–16 节保留原应用实例的操作与测速记录。

8 卡推理服务的外部地址和 cURL、Python 示例见[API接口文档](./API接口文档.md)。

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

## 3. 从魔哈拉取并校验模型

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

模型页面显示约 52.63 GiB。如果 LFS 下载中断，进入原目录继续执行 `git lfs pull`。这次使用令牌成功克隆了 `main` 的 Git 元数据，提交为 `1d2888054a0e468dd0bbbe8d9aa1bcd75c46297f`。LFS 批量接口返回 HTML，显式启用 Basic 认证后仍返回同样的内容，因此改用下载面板推荐的官方 `moha-hub` SDK。

在 `llin` 下创建独立 Python 环境，使用同一 Git 提交下载到临时目录。令牌从隐藏输入读取，仅用于本次下载进程。

```bash
base=/workspace/mnt03/llin
model="$base/models/qwen3-6-27b-step120-opensource"
stage="$base/models/.qwen3-6-27b-step120-opensource-sdk"
sdk="$base/tools/moha-sdk"
python3 -m venv "$sdk"
"$sdk/bin/python" -m pip install 'moha-hub==3.0.1'
mkdir -p "$stage"
rev=$(git -C "$model" rev-parse HEAD)
(
  read -r -s -p 'Moha access token: ' moha_download_token
  printf '\n'
  MOHA_TOKEN="$moha_download_token" MOHA_ENDPOINT='<魔哈站点地址>' \
    "$sdk/bin/moha" download --repo-type models --revision "$rev" --resume \
    --local-dir "$stage" shun-feng/qwen3-6-27b-step120-opensource
)
```

SDK 退出码为 `0`，下载目录约 `53G`。在 10 号机用 `/workspace/mnt03/llin/tools/verify-step120-snapshot.py` 核对 Git 提交里的文件清单、模型配置、tokenizer、权重索引和 15 个权重分片的长度与 SHA-256，结果为 `MODEL_VERIFY_OK=15`。先将只含 Git 元数据的原目录改名为 `qwen3-6-27b-step120-opensource-git-metadata`，再把已校验的临时下载目录改名为 `qwen3-6-27b-step120-opensource`。切换后确认 `config.json` 可读、缓存目录可写。

若后续环境能直接用 Git LFS 下载，可用下面的命令验收。

```bash
test -s "$model/config.json" && test -s "$model/model.safetensors.index.json" &&
  git -C "$model" rev-parse HEAD &&
  git -C "$model" lfs ls-files |
    awk '$2 == "*" && $3 ~ /\.safetensors$/ { n++ } END { print n + 0; exit(n != 15) }'
git -C "$model" lfs fsck --objects HEAD
```

## 4. 提交 8 卡应用实例（已完成）

从「应用实例 → 创建应用实例 → `shun-feng/simple-service`」进入，选择 Chart `v1.0.1` 并打开「部署」。在资源规格列表第 2 页选 `Ascend910 * 8 . 300CPU . 400Gi . 顺丰`，该规格的加速卡节点标签为 `accelerator-type=module-a3-16`。再加节点选择器 `sf=worker10`。平台配额与节点实际可用卡数需分别核对，提交后以调度事件为准。

| 字段 | 实际配置 |
|---|---|
| 首次部署名称 / 实例 ID | `logistics-llm-step120-8npu` |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.30.0-a3` |
| 首次部署的暴露方式 | `ClusterIP`，初验后改用 `Ingress`，见第 6 节 |
| 服务端口 | `8011`，与 `HOST_PORT` 一致 |
| `MODEL_DIR` | `/workspace/mnt03/llin/models/qwen3-6-27b-step120-opensource` |
| `CACHE_DIR` | `/workspace/mnt03/llin/cache/logistics-llm-step120-8npu` |
| `SERVED_MODEL_NAME` | `logistics-llm-step120-8npu` |
| `BIND_HOST` / `HOST_PORT` | `0.0.0.0` / `8011` |
| `TENSOR_PARALLEL_SIZE` / `DATA_PARALLEL_SIZE` | `8` / `1`，单个实例横跨 8 张卡 |
| `MAX_MODEL_LEN` / `MAX_NUM_SEQS` | `128000` / `32` |
| `MAX_NUM_BATCHED_TOKENS` / `GPU_MEMORY_UTILIZATION` | `8096` / `0.95` |
| `VLLM_API_KEY` | 已为新实例生成并配置专用密钥 |

首次部署时，「启动命令」依次填入 `/bin/bash`、`-c` 和下面整段内容。启动配置沿用现网的 vLLM Ascend 参数，将可见设备扩为 8 张，并显式启用服务鉴权。当前生产使用第 9 节验证通过的 MTP4 参数。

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

2026-12-03 15:03:20，平台创建 `logistics-llm-step120-8npu`。实例详情显示 8 张 Ascend 910 独占卡，容器调度到 `jz-myai-prod-worker-10`。首次拉取镜像耗时约 4 分 9 秒。vLLM 日志确认 `TP0` 至 `TP7` 均完成模型权重加载，随后 API 启动。最终实例状态为「健康」，容器为 `Running`，重启次数为 `0`。集群内入口为 `http://logistics-llm-step120-8npu-simple-service.ws-qlt98q:8011`。

## 5. 服务验收（已通过）

1. 权重校验通过并设置独立 API Key 后提交新实例。到「概览」核对 8 卡规格、`jz-myai-prod-worker-10` 和容器状态。若保持 `Pending`，查看「事件」中的 8 卡配额、节点资源及标签匹配结果。
2. 从「日志」确认模型载入、TP8 工作进程和 `8011` 监听就绪。若启动失败，先定位首个模型文件、昇腾通信或推理参数错误。
3. 从新实例「概览 → 访问地址」复制实际集群内地址。在开发容器中用新密钥请求 `/v1/models`，检查返回 `logistics-llm-step120-8npu`。再请求 `/v1/chat/completions`，记录 HTTP 状态、模型别名和是否返回正常正文。
4. 发起 4 路同时到达的短请求，逐条核对 HTTP 状态、模型标识和正文。要量化相对 4 卡的提升，还需用相同提示、输入长度及并发测量首字延迟、总耗时和吞吐。

实际验收在 `worker10-cpu` 容器内完成，使用实例详情中的集群内地址。

| 验收项 | 实际结果 |
|---|---|
| `GET /health` | 就绪 |
| `GET /v1/models` 无密钥 | HTTP `401` |
| `GET /v1/models` 带密钥 | HTTP `200`，返回 `logistics-llm-step120-8npu` |
| `POST /v1/chat/completions` 单条请求 | HTTP `200`，正文为 `OK`，耗时 `4.85 s` |
| `POST /v1/chat/completions` 4 路并发短请求 | 4/4 均为 HTTP `200` 并回复 `OK`，单条耗时约 `5.20–5.29 s` |

首次验收使用短提示，以上耗时只反映这次集群内冒烟测试。外部接口的配对测试见第 7 节。

## 6. 开通外部 Ingress（已完成）

以下为首次开通记录。当前域名见[第 14 节](#14-切换-api-模型名和外部域名)。

1. 在现有 `logistics-llm-step120-8npu` 的「操作 → 编辑」中，将「服务暴露 → 暴露方式」从 `ClusterIP` 改为 `Ingress`，服务端口保留 `8011`。在「Ingress 配置 → 访问域名」填写 `logistics-llm-step120-8npu.my.zspt.myzsjd.com`，保存配置。
2. 回到「概览 → 访问地址」，核对平台同时显示外部域名和集群内地址。原容器仍在 `jz-myai-prod-worker-10`，状态为 `Running`，重启次数为 `0`。
3. 从本机浏览器打开外部 HTTPS 的 `/v1/models`，确认域名可达且无密钥请求被拒绝。再从开发容器通过同一个外部域名带独立 API Key 请求模型列表和对话接口。

| 验收项 | 实际结果 |
|---|---|
| 外部 API Base URL | `https://logistics-llm-step120-8npu.my.zspt.myzsjd.com/v1` |
| `GET /v1/models` 无密钥 | HTTP `401` |
| `GET /v1/models` 带密钥 | HTTP `200`，返回 `logistics-llm-step120-8npu` |
| `POST /v1/chat/completions` | HTTP `200`，正文为 `OK` |

## 7. 外部 URL 调用速度对比

使用[测速脚本](../scripts/benchmark_logistics_external_api.py)从同一个客户端访问两个外部 HTTPS 地址，从 `4` 卡的 `logistics-llm` 和 `8` 卡的 `logistics-llm-step120-8npu` 各取 6 条正式样本。每轮为同一条中文物流提示，交替交换先后顺序，关闭思考，单请求并发，固定生成 128 个 token。两个端点各一次预热，预热耗时排除在统计外。样本使用每批唯一的提示标记，减少完整提示在前一批请求中的缓存命中。

```bash
python scripts/benchmark_logistics_external_api.py --rounds 6 --max-tokens 128 \
  --output logistics-external-latency.json
```

脚本默认分别通过隐藏提示读取两套推理 API Key，也可通过 `LOGISTICS_4CARD_API_KEY` 和 `LOGISTICS_8CARD_API_KEY` 提供。请求各自固定到对应 HTTPS 端点，请求头、提示内容和生成文本均不写入结果文件。若只检查访问，使用 `--check`，当前两个端点无密钥时均返回 `401`。

完整耗时从发送请求计到流式 `[DONE]`。端到端 token/s 为完整请求返回的生成 token 数除以完整耗时。首个输出片段是客户端可见时间。如果首末输出片段的到达时间差少于 50 毫秒，脚本将该样本的独立解码速度标为 `null`，防止把集中到达的流式片段误当作模型的真实解码速度。

2026-12-03 16:17，从 `worker10-cpu` 开发容器通过各自的外部 HTTPS 域名完成 6 组配对，12 条请求全部通过。每组输入 token 数一致，每条正式响应生成 128 token。

| 指标（中位数） | yehairui `logistics-llm`，4 卡 | `logistics-llm-step120-8npu`，8 卡 |
|---|---:|---:|
| 完整响应耗时 | 1.627 s | 1.360 s |
| 端到端输出速度 | 78.67 token/s | 94.20 token/s |
| 客户端首个输出片段 | 1.626 s | 1.359 s |

8 卡服务 6 组都更快，完整耗时中位数低 16.4%，端到端输出速度中位数高 19.7%。12 条响应的首末输出片段到达跨度均小于 1.1 ms，表现为集中到达，无法从这次外部测试拆出真实首 token 延迟或独立解码速度。该结果描述本次单并发外部调用体验，未控制线上排队、网关和部署差异。原始计时数据保存在 `/workspace/mnt03/llin/logs/logistics-external-4card-vs-8card-verified-20261203.json`。

## 8. 外部 HTTPS 的 48K 等长输出测试

沿用两个外部域名和同一个 `worker10-cpu` 客户端。将固定输出长度增为 `49,152` token（48 × 1024）。两端各做一次 128 token 预热后，同时发送同一条正式请求。每套服务各处理一条请求，减少先后测量带来的负载时差。同一段流返回的输出片段可能包含多个 token，运行中进度只记作片段数量，最终采用接口返回的 token 用量。

```bash
python scripts/benchmark_logistics_external_api.py --rounds 1 --parallel-pair \
  --max-tokens 49152 --timeout 1800 --output logistics-external-49152.json
```

2026-12-03 16:29 开始正式配对。两个请求均完成，服务端用量回执均为 63 个输入 token、49,152 个输出 token。

| 指标 | yehairui `logistics-llm`，4 卡 | `logistics-llm-step120-8npu`，8 卡 |
|---|---:|---:|
| 完整响应耗时 | 416.825 s | 348.123 s |
| 端到端输出速度 | 117.920 token/s | 141.191 token/s |
| 客户端首个输出片段 | 2.262 s | 1.730 s |

8 卡这次早 68.702 秒完成，完整耗时缩短 16.5%，端到端输出速度提高 19.7%。48K 将绝对耗时差拉到 1 分 8.7 秒，相对降幅与 128 token 的 6 组配对中位数（16.4%）接近。长输出只测了 1 组，结果尚不能代表长输出延迟的分布。原始计时数据保存在 `/workspace/mnt03/llin/logs/logistics-external-49152-pair-20261203.json`。

## 9. 自有 8 卡服务的 MTP 调优

实验只更新和调用 `logistics-llm-step120-8npu`。保留 `worker10`、TP8、权重、缓存路径、镜像和 HTTPS 网关。开启版通过 `--speculative-config` 设置 `qwen3_5_mtp` 与草稿深度，关闭版只移除这一参数。保存前确认在途请求和排队数均为 0。平台 Deployment 使用 `maxSurge: 0`、`maxUnavailable: 1`，更新会替换旧容器。每次替换后等外部 `/health` 通过，再做 128 token 短预热。

短输出使用 6 条 128 token 请求，长输出使用 2 条 4,096 token 请求。不同配置重复同一组提示、长度与采样参数，测试从同一个 `worker10-cpu` 客户端访问自有外部 HTTPS 地址。48K 使用第 8 节的相同提示批次和长度。以下命令以 128 token 为例。

```bash
python scripts/benchmark_logistics_external_api.py --model logistics-llm-2 \
  --rounds 6 --max-tokens 128 --prompt-tag mtp128-20261203 --timeout 1800 \
  --output mtp-128-result.json
```

另外通过 `/metrics` 取样，计算测量窗口内被目标模型接受的草稿 token 数除以草稿 token 总数。MTP3 的 128 token 组接受 564/1,002（56.3%），4,096 token 组接受 5,884/7,314（80.4%）。接受率取决于输入和实际输出，保留端到端耗时作为选择配置的主指标。[vLLM 草稿接受指标](https://docs.vllm.ai/en/latest/features/speculative_decoding/acceptance_metrics/)

| 配置 | 128 token 完整耗时中位数（6 条） | 4,096 token 完整耗时中位数（2 条） | 49,152 token 完整耗时（1 条） |
|---|---:|---:|---:|
| MTP 关闭 | 2.335 s | 70.612 s | 870.613 s |
| MTP3 | 1.417 s | 32.351 s | 348.123 s |
| MTP4 | **1.365 s** | **29.895 s** | **297.600 s** |

48K 的三种配置都报告了 63 个输入 token 和 49,152 个输出 token。关闭时为 56.46 token/s，MTP3 为 141.19 token/s。MTP3 在本次长输出对照中节省 522.490 秒，耗时减少 60.0%。MTP3 的 48K 样本来自第 8 节，MTP 关闭后的样本在同一实例上用相同提示批次复跑。

MTP4 以同批次完整返回 49,152 token，端到端输出速度 165.16 token/s。相对 MTP3，128、4,096 和 49,152 token 的总耗时分别再下降 3.7%、7.6% 和 14.5%。128 token 有 5/6 条更快，4,096 token 有 1/2 条更快且两条的中位数更低。长输出每个配置只有一条。MTP4 长输出窗口接受 39,255/40,096 个草稿 token，其中第 4 个位置接受 9,707 次，确认第四个草稿 token 参与运行。

保留线上 `qwen3_5_mtp`，`num_speculative_tokens=4`、`rejection_sample_method=standard`。实例在 `jz-myai-prod-worker-10` 上健康运行，容器重启次数为 0。外部 HTTPS 的 `/health` 返回 `200`，未携带密钥的 `/v1/models` 返回 `401`，带密钥的正常短对话返回 `200` 和 `OK`。回退时可在自有实例的启动命令中把 `num_speculative_tokens` 改回 `3`，等待健康检查恢复。

原始样本位于 `worker10` 的 `/workspace/mnt03/llin/logs/`，命名前缀分别为 `logistics-mtp-20261203-k3`、`logistics-mtp-20261203-off-run` 和 `logistics-mtp-20261203-k4-run`。本轮覆盖单请求延迟，更大的推测深度见第 10 节，多并发仍需独立验证。

## 10. MTP5、6、7 深度对照

2026-12-04 在 `logistics-llm-step120-8npu` 上依次设置 `num_speculative_tokens` 为 `5`、`6`、`7`，最后恢复 `4` 并复测。每档均通过浏览器编辑自有应用实例并保存，编辑前核对在途和排队请求为 0。测速从 `worker10-cpu` 通过同一个外部 HTTPS 接口执行。通过 `/metrics` 确认引擎进程已更换，再检查实际草稿 token 数和推测步数之比等于该档配置。

沿用第 9 节的三组提示和输出长度。每档每种长度先做 128 token 预热。下表四档均为同日测试。回读原始 JSON，逐组确认提示批次、输入 token 数以及完整的固定输出长度都一致。

| 深度 | 128 token 完整耗时中位数（6 条） | 4,096 token 完整耗时中位数（2 条） | 49,152 token 完整耗时（1 条） | 49,152 token 端到端速度 |
|---|---:|---:|---:|---:|
| MTP4 | **1.446 s** | 31.228 s | 300.713 s | 163.45 token/s |
| MTP5 | 1.455 s | 30.125 s | 269.330 s | 182.50 token/s |
| MTP6 | 1.518 s | 31.807 s | **247.420 s** | **198.66 token/s** |
| MTP7 | 1.562 s | **29.587 s** | 278.193 s | 176.68 token/s |

长输出单样本中，MTP6 相比 MTP4 提前 53.293 秒完成，耗时降低 17.7%。同一对照中，MTP5、MTP6、MTP7 的 48K 草稿接受率分别为 96.5%、95.9%、76.0%。128 token 下 MTP4 和 MTP5 的中位数相差约 9 毫秒，两者都快于 MTP6、MTP7。MTP7 在两条 4,096 token 请求上的中位数比 MTP4 低约 5.3%。

线上默认按日常短答延迟选择 MTP4。恢复后 10 号机容器处于健康状态，外部 HTTPS 的健康检查返回 `200`、无密钥模型列表返回 `401`、带密钥短对话返回 `200` 和 `OK`。48K 单请求优先级更高的场景中，MTP6 是本轮已测配置里最快的。原始样本保存在 `/workspace/mnt03/llin/logs/`，文件名前缀为 `logistics-mtp-sweep-20261204-k`。本轮只验证单并发，48K 每档各测一次。

## 11. SSE 流式缓冲定位

2026-12-04 在 `worker10` 上，从 `logistics-llm-step120-8npu` 的推理容器用同一个客户端对照不同访问路径。实例运行 TP8、MTP4。通过魔哈「应用实例 → 概览 → 容器组 → 更多操作 → 终端」进入容器，使用其现有 `VLLM_API_KEY`。

1. 分别访问容器回环地址 `127.0.0.1:8011`、实例的集群内 Service 地址和外部 HTTPS 域名。每条路径先预热一次，正式请求使用 HTTP/1.1、`POST /v1/chat/completions`、`stream=true`、`temperature=0`，关闭思考，并令 `min_tokens` 与 `max_tokens` 相同、`ignore_eos=true`。同组各路径使用同一提示，轮换请求顺序，保持单并发。
2. 从同一个计时点记录响应头、首个含正文的 SSE 事件、末个含正文的事件以及 `[DONE]`。通过最后的用量回执确认实际生成长度。表中的首段时间从发请求到首个正文事件，首末间隔反映客户端接收正文的过程。所有时间均为毫秒中位数。

| 固定输出 | 路径 | 请求数 | 响应头 | 首段正文 | 首末间隔 | 完整耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128 token | 容器回环 | 3 | 3.7 | 169.6 | 1,235.2 | 1,405.5 |
| 128 token | ClusterIP Service | 3 | 4.4 | 174.3 | 1,278.9 | 1,473.8 |
| 128 token | 外部 HTTPS | 3 | 1,457.1 | 1,457.2 | 0.8 | 1,458.0 |
| 1,024 token | 容器回环 | 2 | 3.7 | 167.0 | 9,448.6 | 9,615.8 |
| 1,024 token | ClusterIP Service | 2 | 4.8 | 168.9 | 9,737.1 | 9,906.2 |
| 1,024 token | 外部 HTTPS | 2 | 2,029.3 | 2,029.4 | 8,165.0 | 10,194.5 |

128 token 的外部响应在首段到达后 1.5 毫秒内送完全部正文。1,024 token 的两条外部响应都在首批送达时集中释放 58 个正文事件，随后继续成批到达。回环和 Service 在两种长度下都从约 0.17 秒开始持续送出正文。

3. 在「资源 → 列表视图 → Ingress → 查看」核对 `ingressClassName: nginx`，路由指向本实例的 `ClusterIP` Service 和 `http` 命名端口，Service 端口为 `8011`。Ingress 资源未显式设置响应缓冲注解。再从同一容器直连 Ingress 状态中可达的内网地址，保持原外部域名的 Host、TLS SNI 和证书校验。先用 `/health` 的 `200` 和无密钥 `/v1/models` 的 `401` 核对路由，再交替测试内网 Ingress 和外部域名各 3 条 128 token 请求。

| 128 token 路径 | 请求数 | 首段正文中位数 | 首末间隔中位数 | 完整耗时中位数 |
| --- | ---: | ---: | ---: | ---: |
| NGINX Ingress 内网 HTTPS | 3 | 1,416.7 ms | 0.9 ms | 1,417.6 ms |
| 外部 HTTPS | 3 | 1,462.7 ms | 0.9 ms | 1,463.7 ms |

**成批送达从 NGINX Ingress 开始。** 绕过公网直接访问 Ingress 仍可复现。两条 HTTPS 路径均返回 `Server: nginx/1.21.5` 和 `Transfer-Encoding: chunked`，此轮 `Accept-Encoding: identity` 下响应无 `Content-Encoding`。修复前应核对该路由生成的 NGINX 配置，确认 `proxy_buffering` 的实际取值。按控制器类型对该路由关闭响应缓冲后，使用同样的 128 和 1,024 token 复测首段及首末间隔。本轮仅做只读检查和调用测量。 [Ingress-NGINX 代理缓冲](https://kubernetes.github.io/ingress-nginx/user-guide/nginx-configuration/annotations/#proxy-buffering) · [NGINX Ingress Controller 注解](https://docs.nginx.com/nginx-ingress-controller/configuration/ingress-resources/advanced-configuration-with-annotations/)

## 12. 关闭 8 卡 Ingress 响应缓冲的权限核对

2026-12-04 核对目标 `ws-qlt98q/logistics-llm-step120-8npu-simple-service`。魔哈「应用市场 → simple-service → v1.0.1」的 JSON Schema 和默认 Values 均只列出 `ingress.host`。在 8 卡推理容器中使用其现有 Kubernetes 身份，读取该 Ingress 和 `IngressClass/nginx` 均返回 HTTP `403`，针对该 Ingress 的 `SelfSubjectAccessReview` 返回 `patch=false`。本次权限核对未提交线上变更，关闭后的复测待执行。

取得授权管理入口后，先读取 `IngressClass/nginx` 的 `.spec.controller` 和目标 Ingress 的现有注解。只对上述资源设置控制器对应的响应缓冲注解。社区 Ingress-NGINX 使用 `nginx.ingress.kubernetes.io/proxy-buffering: "off"`，F5 NGINX Ingress Controller 使用 `nginx.org/proxy-buffering: "false"`。变更后核对原 Pod、HTTPS 和无密钥 `401`，再按第 11 节对集群 Service 和外部 HTTPS 重跑 128、1,024 token 的同组请求。 [Ingress-NGINX 代理缓冲](https://kubernetes.github.io/ingress-nginx/user-guide/nginx-configuration/annotations/#proxy-buffering) · [F5 注解](https://docs.nginx.com/nginx-ingress-controller/configuration/ingress-resources/advanced-configuration-with-annotations/)

## 13. 更新魔哈显示名称

2026-12-04 在自有 8 卡实例的「操作 → 编辑」中将「名称」填写为 `logistics-llm-2` 并保存。列表显示新名称，实例 ID 仍为 `logistics-llm-step120-8npu`。保存后原 Pod 继续运行，容器状态为 `Running`，应用状态为健康。

通过原外部 HTTPS 域名验证，无密钥 `/v1/models` 返回 `401`，带密钥的模型列表返回 `200` 并列出 `logistics-llm-step120-8npu`，用该模型名调用普通对话返回 `200` 和 `OK`。应用接入示例见[API接口文档](./API接口文档.md)。

## 14. 切换 API 模型名和外部域名

2026-12-04 在编辑自有 8 卡实例前，验证 `logistics-llm-2.my.zspt.myzsjd.com` 可以解析、TLS 证书匹配，且新入口的 `/health` 返回 `404`。确认旧入口的在途和排队请求均为 0 后，只在实例的 JSON 配置中更新 `ingress.host`、`SERVED_MODEL_NAME` 和 `--served-model-name`。主模型名放在首位，旧模型名作为第二个别名。实例配置提交后由平台重建容器。

| 调用项 | 当前值 |
| --- | --- |
| 外部 API Base URL | `https://logistics-llm-2.my.zspt.myzsjd.com/v1` |
| 主模型名 | `logistics-llm-2` |
| 兼容模型名 | `logistics-llm-step120-8npu` |
| 集群内入口 | `http://logistics-llm-step120-8npu-simple-service.ws-qlt98q:8011` |

新 Pod 在 10 号机完成初始化。新域名的 `/health` 返回 `200`，无密钥 `/v1/models` 返回 `401`。带原实例 Key，从集群内和外部查询都列出两个模型名。新地址接受主模型名和兼容模型名，响应的 `model` 均为 `logistics-llm-2`。普通对话和流式对话都返回 `OK`。旧外部域名上的 `/v1/models` 返回 `404`，外部调用方需要切换到新域名。

测速脚本使用新域名，保留旧 `--model` 参数作为选中同一 8 卡端点的兼容写法。调用示例见[API接口文档](./API接口文档.md)。

## 15. 自有 8 卡服务启用双 API Key

2026-12-04 为 `logistics-llm-2` 增加了 `sk-` 开头的实例 Key。原 `VLLM_API_KEY` 保留，新 Key 放在 `VLLM_API_KEY_SK`。启动命令先把原 Key 加入 Bash 数组，再在新变量有值时把它加入同一数组，通过 `--api-key "${api_keys[@]}"` 传给 vLLM。

保存前核对在途和排队请求均为 0。保存后新 Pod 在 10 号机启动，从进程启动参数确认 `--api-key` 收到的两个值分别来自以上两个变量。接口地址和主模型名见第 14 节。

等待外部 HTTPS 的 `/health` 返回 `200`，再从同一个客户端分别用两把 Key 调用。无 Key 的 `/v1/models` 返回 `401`。

| 凭据 | 模型查询 | 普通对话 | 流式对话 |
| --- | --- | --- | --- |
| 原实例 Key | `200`，含 `logistics-llm-2` | `200`，正文为 `OK` | `200`，正文为 `OK`，收到 `[DONE]` |
| 新 `sk-` Key | `200`，含 `logistics-llm-2` | `200`，正文为 `OK` | `200`，正文为 `OK`，收到 `[DONE]` |

## 16. 停用原实例 Key

2026-12-04 在确认可以停用原 Key、在途和排队请求均为 0 后，仅修改自有 8 卡实例的鉴权配置。移除 `VLLM_API_KEY`，保留 `VLLM_API_KEY_SK`，启动时校验该变量非空并通过 `--api-key "$VLLM_API_KEY_SK"` 传给 vLLM。保存后平台重建容器，核对新 Pod 的环境和启动参数，确认只配置了现有的 `sk-` Key。

新容器就绪后，外部 `/health` 返回 `200`。使用旧 Key 调用 `/v1/models`、`/v1/chat/completions` 均返回 `401`，无 Key 的 `/v1/models` 也返回 `401`。使用新 Key 查询模型和发送普通对话均返回 `200`，对话正文为 `OK`。本地流式脚本已换用新 Key，实测收到 `OK` 和流结束事件。

## 17. 迁移到魔哈推理服务

2026-12-04 迁移至同一个顺丰工作空间的「推理服务」入口。

1. 在「应用实例」中核对原 8 卡 `logistics-llm-2` 和 yehairui 的原 4 卡 `logistics-llm` 的在途与排队请求均为 0。依次选择「操作 → 停止」，确认两个实例均显示「已暂停」，且容器列表为空。
2. 进入「推理服务 → 创建推理服务」，选择 `system/vllm-ascend` 并点击「部署」。模板版本为 `1.0.21`，引擎版本选 `v0.23.0 (CANN 9.1)`，硬件选 `A3`。显示名和 API `model` 均设为 `logistics-llm`。暂停的 4 卡实例仍占用同名资源 ID，因此新推理服务 ID 使用 `logistics-llm-inference`。
3. 选 `Ascend910 * 8 . 300CPU . 400Gi . 顺丰`，使用节点选择器 `sf=worker10` 和单副本。模型来源选本地目录 `/workspace/llin-model`，使用 `extraVolumes` 和 `extraVolumeMounts` 把 10 号机上的 `/mnt03/llin/models/qwen3-6-27b-step120-opensource` 只读挂载到该路径。复用第 3 节校验过的 `llin` 权重。
4. 在引擎参数中设置 TP8、BF16、128,000 token 上下文、最大并发序列 32、批处理 token 上限 8,192、NPU 显存使用率 0.90，以及异步调度。MTP 使用 `qwen3_5_mtp`，深度为 3，草稿模型设置 `enforce_eager: true`，图模式为 `FULL_DECODE_ONLY`，关闭前缀缓存。`runtime.env` 使用 `NCCL_IB_DISABLE=1`、`HCCL_OP_EXPANSION_MODE=AIV`、`HCCL_BUFFSIZE=512`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`、`OMP_PROC_BIND=false`、`OMP_NUM_THREADS=1`、`TASK_QUEUE_ENABLE=1`。推理端口为 8000，访问类型为 `NodePort`。 [vLLM Ascend 0.23.0 模型部署指南](https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.html)
5. 在 `runtime.env` 的 `VLLM_API_KEY` 中填写现有的 `sk-` Key。启动参数使用 `--api-key "${VLLM_API_KEY:?Configure VLLM_API_KEY before deploy}"`，该变量缺失或为空时启动会失败。用户在平台确认提交。
6. 从服务「概览」和容器核对实际调度节点 `jz-myai-prod-worker-10`、镜像 `quay.io/ascend/vllm-ascend:v0.23.0-a3`、`vllm-ascend` 包版本 `0.23.0`、模型目录只读挂载及 8 个张量并行 rank。平台分配的内部入口为 `http://10.200.100.2:30750`。
7. 等待权重加载和图编译完成。核对 Deployment 的就绪副本与可用副本均为 1，容器为 `Running`、重启 0 次，魔哈概览显示「健康」。从集群内分别通过 Service 和 NodePort 发送同样的对话请求。请求 `model` 为 `logistics-llm`，提示词为「请只回复 OK。」，`max_tokens=32`、`temperature=0`、关闭思考。

| 路径 | `/health` | 无 Key 查询模型 | 使用 `sk-` Key 查询模型 | 普通对话 | SSE 对话 |
| --- | --- | --- | --- | --- | --- |
| `http://logistics-llm-inference-vllm-ascend.ws-qlt98q:8000` | `200` | `401` | `200`，含 `logistics-llm` | `200`，`OK` | `200`，`OK`，收到 `[DONE]` |
| `http://10.200.100.2:30750` | `200` | `401` | `200`，含 `logistics-llm` | `200`，`OK` | `200`，`OK`，收到 `[DONE]` |

这两个入口均用于内网。新实例只分配了 NodePort，「发布服务」在控制台中不可用，当前暂无外部 HTTPS 地址。从本地 Windows 环境测试内网地址时，HTTP 连接未能建立。cURL、Python 示例和请求参数见[API 接口文档](./API接口文档.md)。

## 18. 推理服务 48K 输出并发测试

2026-12-07，从集群内访问 8 卡 `logistics-llm` 的 NodePort `http://10.200.100.2:30750`。容器的实际启动参数为 TP8、`--max-num-seqs 32`、`--max-num-batched-tokens 8192` 和 `--max-model-len 128000`。开测前通过 `/metrics` 确认运行和排队请求均为 0。

1. 同时发出 33 条短请求，每条固定生成 128 token。33 条在 5.04 秒内全部完成，观测到运行峰值 32 条、等待峰值 1 条，验证运行槽满后请求会排队。
2. 等待引擎再次空闲，同时发出 32 条长请求。每条使用同类物流交接手册提示，用请求编号区分，关闭思考，设置 `temperature=0`、`max_tokens=min_tokens=49152`、`ignore_eos=true`，以 SSE 读取响应。仅当收到 `[DONE]` 且接口用量回执的 `completion_tokens` 为 49,152 时，计为完整完成。
3. 测试过程中采集 `/metrics` 的在运行请求数、排队请求数、KV 缓存占比和抢占次数。每条请求按首段正文到达时间和流结束时间计算延迟。 [vLLM 0.23.0 调度参数](https://docs.vllm.ai/en/v0.23.0/cli/serve/#max-num-seqs) · [vLLM 0.23.0 指标](https://docs.vllm.ai/en/v0.23.0/usage/metrics/)

| 指标 | 32 路长输出实测 |
| --- | ---: |
| 完整完成 | 32/32，每条 49,152 个输出 token |
| 单条输入 | 54–55 token |
| 首段正文，中位数 / 最大值 | 0.715 / 0.718 秒 |
| 单条完整耗时，最小值 / 中位数 / 最大值 | 827.45 / 833.89 / 846.42 秒 |
| 整批用时 | 846.43 秒 |
| 整批输出及平均吞吐 | 1,572,864 token，1,858.2 token/s |
| 运行峰值 / 观测到的等待峰值 | 32 / 0 |
| KV 缓存峰值 / 抢占次数 | 66.43% / 0 |

请求全部完成后，`/health` 返回 `200`，运行、排队及 KV 缓存占用回到 0。当前配置下已验证单批 32 路短输入、48K 输出并发。持续混合负载和长输入场景需要单独测量。运行和排队指标来自引擎，首段和整批耗时由同一集群内客户端测得。

## 19. 20 路满上下文最长输出测试

2026-12-07，从集群内使用第 18 节的同类物流交接手册提示测试 `logistics-llm`。保持现有 TP8、`--max-num-seqs 32`、`--max-model-len 128000` 和 NodePort 配置。启动前确认运行和排队请求均为 0。

1. 对 20 个带编号的提示分别调用 `/tokenize`。短调用的用量回执验证输入计数与分词接口一致。20 条请求的输入为 54–55 token，按 `128000 - prompt_tokens` 得到每条最长输出 127,945–127,946 token，目标输出合计 2,558,910 token。
2. 同时发出 20 条 SSE 请求。关闭思考，设置 `temperature=0`、`ignore_eos=true`，将 `min_tokens` 与 `max_tokens` 均设为该请求的输出上限。逐条检查最终用量之和为 128,000 token、`finish_reason=length` 且收到 `[DONE]`。
3. 通过引擎 `/metrics` 采集运行数、等待数、KV 缓存使用比例及抢占计数增量。首段正文和完整响应由同一集群内客户端计时。 [vLLM 0.23.0 上下文配置](https://docs.vllm.ai/en/v0.23.0/cli/serve/#max-model-len) · [vLLM 0.23.0 指标](https://docs.vllm.ai/en/v0.23.0/usage/metrics/)

| 指标 | 20 路满上下文实测 |
| --- | ---: |
| 完整完成 | 20/20，每条输入与输出合计 128,000 token |
| 首段正文，中位数 / 最大值 | 0.694 / 0.696 秒 |
| 单条完整耗时，最小值 / 中位数 / 最大值 | 2,076.86 / 2,083.08 / 2,093.85 秒 |
| 整批用时 | 2,093.86 秒（约 34 分 54 秒） |
| 整批输出及平均吞吐 | 2,558,910 token，1,222.1 token/s |
| 运行峰值 / 采样等待峰值 | 20 / 0 |
| KV 缓存峰值 / 抢占次数 | 97.89% / 0 |

20 条流均达到目标长度并收到 `[DONE]`。测试后 `/health` 返回 `200`，运行、排队和 KV 缓存占用均回到 0。峰值时 KV 缓存剩余约 2.11 个百分点。该结果覆盖一次无背景流量的短输入、最长输出批次。

## 20. 物流语言模型汇报指标补测

2026-12-07，在现有 `logistics-llm` 单副本（10 号机、8 颗 Ascend 910 芯片、TP8、BF16）上从集群内访问 NodePort。使用 `/tokenize` 把输入固定为 128 token，关闭思考，固定生成 128 token，逐条核对用量及 SSE 结束标记。预热后确认引擎空闲，从 32 个客户端各连续发 4 条请求。以下结果是 22 秒短时压测的观测值。

| 指标 | 本轮实测 |
| --- | ---: |
| 请求成功 / 并发峰值 | 128/128 / 32 |
| 首段正文 TTFT（P50 / P95） | 718.2 / 3,485.5 ms |
| 完整响应耗时（P50 / P95） | 5,211.1 / 6,965.8 ms |
| 单路 TPOT（P50）及生成速度 | 32.1 ms/token，31.1 token/s |
| 短时 QPS / 整批输出吞吐 | 5.818 请求/s / 744.7 token/s |
| 相邻 SSE 正文片段间隔（P95） | 237.4 ms |
| 每条请求最大 SSE 正文片段间隔（P95） | 318.8 ms |
| HBM 设备占用（负载中两次采样） | 59,436–59,704 MB/芯片，8 芯片共 476,570 MB |
| 采样等待峰值 / 抢占次数 | 0 / 0 |

TPOT 按单条流的首尾正文间隔除以 127 个输出 token 间隔计算，表内 31.1 token/s 取其中位值倒数。MTP 可以把多个 token 放在一次 SSE 输出中，ITL 列按客户端收到的相邻正文片段计时。HBM 为 `npu-smi info` 的整芯片占用，含 vLLM 预留缓存，8 芯片合计约 465.4 GiB。当前上下文窗口为 128,000 token，含输入和输出。测试后 `/health` 返回 `200`。 [vLLM 0.23.0 指标说明](https://docs.vllm.ai/en/v0.23.0/usage/metrics/)

## 21. 16K 输入与 16K 输出汇报指标

2026-12-07，从集群内对当前 `logistics-llm` 的 NodePort 发起一批 32 路同时请求。使用 8 种合成物流交接提示并通过 `/tokenize` 将每条输入校准为 16,384 token。关闭思考，固定生成 16,384 token。原配置的最大上下文为 128,000 token，这批请求每条实际占用的上下文为 32,768 token。正式请求从空闲实例开始，逐条核对用量、`finish_reason=length` 和 SSE 结束标记。

| 指标 | 同一批实测 |
| --- | ---: |
| 完整完成 / 整批耗时 | 32/32 / 344.106 秒 |
| 首段正文 TTFT（P50 / P95） | 25,192.96 / 44,482.02 ms |
| 完整响应（P50 / P95） | 330,726.09 / 335,008.96 ms |
| 单路 TPOT（P50）及生成速度 | 18.66 ms/token，53.59 token/s |
| 批次 QPS / 整批输出吞吐 | 0.09299 请求/s / 1,523.62 token/s |
| 全部相邻 SSE 正文片段间隔（P95） | 70.08 ms |
| 每条请求最大 SSE 正文片段间隔（P95） | 3,455.31 ms |
| 运行峰值 / 采样等待峰值 / 抢占 | 32 / 30 / 0 |
| KV 缓存峰值 | 47.91% |
| HBM 设备占用（负载中 22 次采样） | 59,517–60,008 MB/芯片，8 芯片合计峰值 478,998 MB |

等待集中在长输入预填充阶段，进入全量生成后等待数回到 0。HBM 来自 `npu-smi info`，含缓存预留，约 58.1–58.6 GiB/芯片，整机采样峰值约 467.8 GiB。QPS 为整批完成数除以整批耗时。单位 token 时延、单路速度和两种 ITL 按第 20 节的口径计算。结束后 `/health` 返回 `200`，运行、等待和 KV 缓存占用均回到 0。
