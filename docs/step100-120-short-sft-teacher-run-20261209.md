# Step 100→120 短轨迹 SFT 教师生成运行记录（2026-12-09）

## 复核后的训练导出

本地 `accepted_train_sft.jsonl` 现有 **60 条**。进一步复核后，`task_000002` 因混用维修状态与设备台账状态被剔除，`task_000151`、`task_000194`、`task_000197` 因用展示列关联运单事件并误判为无事件被剔除。原始候选与审阅批次留档，最终排除决定记录在 `teacher_run/reviews_recheck_4.jsonl`，后续重新合并仍会排除。16 道验证题继续留作评估。

校验器复跑覆盖 64 道候选，60 条进入训练导出，结构错误 0。导出的工具调用共 341 次，轮数分布为 0 轮 1 条、2 轮 27 条、3 轮 19 条、4 轮 13 条。

### 轨迹 SFT 格式核对

- 当前 `messages + tools` JSONL 保留原题、同一 assistant 消息里的并行调用、按 ID 对应的工具返回和最终回答，适合作为轨迹 SFT 源数据。所有带调用的 59 条直接渲染都会报错，因 `function.arguments` 为 JSON 字符串，而本地 Qwen 模板要求对象。
- 解码参数后，用本地 Qwen 的聊天模板和 tokenizer 实测，60 条均可完整渲染，341 次工具调用和 88 个并行轮保持原样。按仓库助手掩码规则检查 223 条助手消息，工具调用和最终回复进入监督，系统、用户和工具返回只提供上下文。样本没有独立的 `reasoning_content`。
- 普通嵌套 Parquet 往返会给不同工具补出不存在的空参数，并改变工具 schema 的序列化结果。将消息和工具定义分别作为 JSON 列保存到 Parquet，再在渲染前解码，60 条样本的渲染结果均和源数据一致。仓库的 Qwen 自定义 SFT 加载器已支持读取这两列，并继续兼容既有嵌套 Parquet。
- 完整轨迹中位数 4,379 tokens，最长 13,424 tokens。36 条超过 4,096，7 条超过 8,192。以当前模板实测，`max_length=16384` 可以覆盖，配合 `truncation=error` 保留完整工具回合。本次做了本地模板、分词和掩码核对。

### 已转换的 veRL 训练文件

本地训练输入是 `data/step100-120-short-sft-seed/train_trajectory_sft.parquet`，共 60 行。`messages` 和 `tools` 为 UTF-8 JSON 文本列，`function.arguments` 已在转换时解码为对象。每行另保留 `task_id` 和 `sample_id`。转换和复核记录均存放在项目内的种子目录。

从项目根目录重建可以运行下面的命令。

```bash
python scripts/prepare_short_trajectory_sft.py --input data/step100-120-short-sft-seed/accepted_train_sft.jsonl --output data/step100-120-short-sft-seed/train_trajectory_sft.parquet
```

veRL 设置如下。验证集继续为 16 道原题，供真实工具推理评估。

```yaml
data:
  train_files: data/step100-120-short-sft-seed/train_trajectory_sft.parquet
  messages_key: messages
  tools_key: tools
  enable_thinking_default: false
  max_length: 16384
  pad_mode: no_padding
  truncation: error
  custom_cls:
    path: scripts/qwen36_assistant_mask_sft_dataset.py
    name: Qwen36AssistantMaskSFTDataset
```

本地 CPU 用仓库内的 veRL 数据读取逻辑及 Qwen tokenizer 逐条复核，60 条的 token 序列与源轨迹一致，最长 13,424 tokens。341 次调用和 88 个并行轮完整保留，85,435 个助手 token 参与监督。复核记录为同目录下的 `trajectory_sft_tokenization_gate.json`。

训练环境可用 `scripts/check_repair_sft_dataset.py` 读取该 Parquet，并传入目标模型目录和 `--max-length 16384` 核对 token 与 loss mask。

### 原始基座试训与思考模式

使用 `scripts/run_short_trajectory_sft_pilot.sh` 从原始 Qwen3.6-27B 的 Hugging Face 权重初始化。脚本使用 `Qwen36ToolTrajectorySFTDataset`，将助手回合开头的空 `<think></think>` 标记从 loss mask 中移除。模型仍看到原模板上下文，工具调用和最终回答继续参与监督，现有非空 `reasoning_content` 也继续参与监督。60 条训练数据含 223 个空思考块，移除 669 个监督 token 后剩余 84,766 个。

试训配置为 8 张 NPU、序列上限 16,384、全局 batch 4、1 个 epoch（15 次优化器更新），从 `/models/Qwen3.6-27B` 读取权重并保存最后一步模型。独立验证配置使用原题和真实沙箱，比较 SFT 前后思考开启时的正确率、工具轮数和墙钟时间。

huawei-05 的运行目录为 `/data3/llin/qwen3.6-27b-verl-grpo/runs/llin-qwen36-base-short-tool-sft-think-mask-20261210-03/`。02 的基座权重已加载，但优化器在首步前申请锁页主机内存时报错。03 在训练进程内让固定版本的 CPU 卸载优化器遵守 `pin_cpu_params=false`，并关闭梯度锁页。继续使用原始基座和全参 SFT。用其中的 `status.txt`、`pilot.log`、`inputs.txt` 和 `tokenization_gate.json` 对照实际加载路径、进度和监督计数。在独立目录部署代码时，给随包的 `code/scripts/` 加 Python 包入口，避免容器中的同名 `scripts` 抢先导入。

### 从原始 rollout 重组思考段

校验 Step 100→120 的 20 个历史分片后，将当前 60 道训练题映射到 240 条原始 rollout，四条原始候选均保留了思考段。参考历史任务意图和有用的取证判断，按实际短轨迹重写各轮的思考，保留 229 个 `reasoning_content`。比如能耗简报将旧思考中的“分钟级时间戳其实来自同一批次”放在批次查询之后，并用统计日取整期。原始长思考中的失败重试、对字段的误读和旧结论留在原始归档。

复查短轨迹的同轮依赖后，将 58 条 SQL 的硬编码日期、报告 ID、部门 ID 或指标值改为当场取值，并在只读数据库重放，确认列、结果和行顺序一致。六份报告在补查结果返回后再写。341 次工具调用与原交付结果保留，其中 85 轮为并行调用。分布为 0 轮 1 条、2 轮 27 条、3 轮 19 条、4 轮 7 条和 5 轮 6 条。留出的 16 道验证题保留给真实工具评估。

文件都在项目本地的 `data/step100-120-short-sft-seed/reasoning_reorganization/`。训练入口是 `train_reasoning_trajectory_sft.parquet`，`turn_notes.txt` 记录按轮重写内容，`source_and_replay_audit.jsonl` 记录原始分片行号、开头原文摘录以及 SQL 复跑，`tokenization_gate.json` 记录本地模板和掩码核对。

```bash
python scripts/prepare_short_trajectory_reasoning_sft.py \
  --pack data/step100-120-short-sft-seed \
  --notes data/step100-120-short-sft-seed/reasoning_reorganization/turn_notes.txt \
  --output data/step100-120-short-sft-seed/reasoning_reorganization
```

按本地检查和 huawei-05 上原始基座 tokenizer 的实际 veRL CPU 门禁，60 条均带有非空思考监督，最长 13,546 tokens，助手监督 91,483 tokens。使用原试训入口时，将 `TRAIN_FILE` 设为新 Parquet，并设置 `ENABLE_THINKING=true`、`EXPECTED_ASSISTANT_LOSS_TOKENS=91483` 和 `EXPECTED_MAX_SEQUENCE_TOKENS=13546`。工具、题面和验证集仍按相同口径设置。上一轮屏蔽空思考的对照试训已跑满 15 步。部署时发现两版的推理权重均需要重新保存，核对见下节。

### 留出评测与权重完整性

评测使用 16 道冻结原题，原始基座和带思考 SFT 都开启 thinking，保持原始工具定义、同版字典和 SQLite，并使用同一解码配置。先按每模型 4 道并发、每题 12 个工具轮上限自由回放，再用独立验收合同核对业务口径和交付物。统计总答对数、正确且六轮内完成数、工具轮数和整批墙钟。基座与 SFT 使用同一组 NPU 和 TP4。脚本为 `scripts/evaluate_short_trajectory_sft.py`，同轮独立只读工具实际并发，Bash 仅支持工作区内的只读命令。

第 15 步目录存在只证明保存流程返回。部署核对显示两版直出的 HF 分片各含 905 个唯一张量，原始模型索引有 1,199 个。缺失项中有 279 个语言模型张量和 15 个未训练的 MTP 张量。扫描全部实际分片后，缺失的语言模型张量也不存在于其他分片。额外分布式状态只存 RNG，无法恢复这批训练后的权重。

修正试训入口为原生 Megatron 保存，`engine.dist_checkpointing_path=null` 保持从同一份原始 HF 权重初始化。在确认模型分布式元数据存在后，用 `scripts/export_megatron_dist_to_hf.py` 单进程重建完整推理文件，并按基座索引核对键、形状和数据类型。临时评测运行在 huawei-05 的 `runs/llin-short-trajectory-thinking-eval-20261210-01/` 下，带思考重跑产物留在 `runs/llin-qwen36-base-short-tool-sft-reasoning-20261210-02-native/`。

### 16 道留出题配对结果

带思考版用 60 条轨迹重跑满 15 步。新导出的 15 个分片包含 1,199 个张量，名称与形状全部匹配，8 个抽样语言层的 BF16 权重相对基座已更新。15 个未参与训练的 MTP 张量逐字节匹配基座。导出时使用一张空闲 NPU 初始化 Ascend 运行时，随后由独立 vLLM 服务加载完整权重。

两版各回放同一批 16 道原题，无教师步骤提示。使用 4 题并发、每轮最多生成 3,072 token、49,152 token 上下文、每次请求超时 210 秒。将两版共 286 个已返回助手回合的请求历史分别用两个模型目录的 tokenizer 重放，模板渲染和 token 序列均一致。正确率以所有 16 道题为分母，按冻结的 SQL 证据和业务验收规则核对。整批墙钟包括请求超时等待，从两版各自的服务就绪后开始计时。

| 指标 | 原始基座 | 带思考短轨迹 SFT |
| --- | ---: | ---: |
| 答对 | 2/16 | 3/16 |
| 4 轮以内答对 | 0/16 | 2/16 |
| 6 轮以内答对 | 2/16 | 3/16 |
| 返回最终答复 | 4/16 | 6/16 |
| 工具轮数中位数 | 12 | 6 |
| 工具调用数中位数 | 25 | 12.5 |
| 单题耗时中位数 | 9 分 47 秒 | 6 分 20 秒 |
| 四并发整批耗时 | 41 分 46 秒 | 30 分 34 秒 |
| 触及 12 轮上限 | 8 | 2 |
| 请求超时 | 3 | 8 |
| 超出上下文长度 | 1 | 0 |

- 唯一新增答对的是跨部门接口 SLA 题 `task_000016`，从 11 轮 30 次调用降到 5 轮 10 次。按接口创建月给出的数值正确，并说明当前配置缺历史版本。
- 两版都答对指定日 MTBF 无数据题 `task_000273` 和成本缺筛选条件题 `task_000276`。工具轮数分别从 5 降到 3、从 5 降到 4，后一题仍可以直接追问用户。
- 三条 SFT 最终答复未通过。能耗题把创建月当成业务周期，另一道 SLA 题从状态推断违约风险，揽收题把环节处理时长直接同下单到揽收的 SLA 比较。

整批耗时缩短 26.8%。三个正确答案都在 5 轮以内，但整体仅答对 3/16。SFT 有 8 道请求超时，部分在少量调用后就退出，轮数中位数包含这些未完成轨迹。此次配对衡量整套短轨迹 SFT 的效果，思考重组和查询步骤修改都包含在内。

服务器评测目录的 `results/base.jsonl`、`results/sft.jsonl` 及各自的 `*.summary.json` 记录真实回放。本地项目的 `data/step100-120-short-sft-seed/evaluation_20261210/paired_review.jsonl` 和 `paired_summary.json` 保存逐题验收与配对统计，`sft.export_manifest.json` 保存权重校验。

### 两轮训练对照

设置 `SFT_EPOCHS=2`、`SAVE_OPTIMIZER_STATE=true`，用同一份原始 Qwen3.6-27B 和相同 60 条思考重组轨迹连续训练 30 步。全局 batch size 为 4，学习率为 `1e-6`。每个 epoch 结束保存原生模型分片、优化器及学习率调度状态和其他训练状态，保留第 15 步和第 30 步两份检查点。

本次运行目录为 huawei-05 的 `/data4/llin/qwen3.6-27b-verl-grpo/runs/llin-qwen36-base-short-tool-sft-reasoning-20261211-2epoch-01/`。原生检查点校验完成后，各自导出完整 HF 权重并回放同一批 16 道留出题。两组采用相同的 vLLM 配置和批次并发度，并行使用两组独立的 4 张 NPU。

训练已完成。两个检查点分别保存于运行目录的 `checkpoints/global_step_15/` 和 `checkpoints/global_step_30/`，各含 16 个模型分片和 16 个优化器分片。校验确认元数据索引引用的分片均存在且读入区间未越界，优化器包含 Adam 一、二阶矩，训练器保存了数据加载器状态。两个 HF 导出均验证出 1,199 个张量，抽样确认第 30 步的语言权重与第 15 步有变化。

每一轮处理了 313,850 个序列 token。按优化器步等权平均，训练 loss 从第一轮的 0.760 降到第二轮的 0.589。两次推理都开启思考，沿用 12 工具轮上限、每次生成请求 210 秒上限和 4 题并发。题面、工具定义和沙箱文件逐项与冻结输入包核对一致。以下正确率以全部 16 题为分母。

| 指标 | 第 15 步 | 第 30 步 |
| --- | ---: | ---: |
| 答对 | 2/16 | 0/16 |
| 6 轮内答对 | 2/16 | 0/16 |
| 返回最终答复 | 4/16 | 6/16 |
| 工具轮数中位数 | 4.5 | 7 |
| 工具调用数中位数 | 10.5 | 13.5 |
| 工具错误总数 | 20 | 52 |
| 请求超时 | 8 | 5 |
| 超出上下文长度 | 4 | 2 |
| 到达 12 轮上限 | 0 | 3 |
| 整批用时 | 25 分 40 秒 | 24 分 39 秒 |

第 15 步通过了指定日期 MTBF 无数据题和成本筛选条件缺失题，分别用了 3 轮和 4 轮。第 30 步分别耗尽工具轮预算和请求超时。第 30 步的六个最终答复均未过严格验收。例如，SLA 题剔除两条异常值后的均值是 107.43 小时，回答为 128 小时。最新一期服务质量题正确定位到唯一组，回答把 1.82% 的原行丢失率和不能用来算该率的计数配在一起。

在本批原题上，第二轮训练降低了拟合 loss，留出题的正确完成率下降。第 15 步在本次配对中更适合作为后续 GRPO 的候选。每个检查点仅测一次 16 题回放，批次耗时包括失败和超时退出。

服务器 `results/step15/` 与 `results/step30/` 保存回放。项目本地 `data/step100-120-short-sft-seed/evaluation_20261211_2epoch/` 中的 `paired_review.jsonl` 和 `paired_summary.json` 保存逐题验收与统计，`checkpoint_validation.json` 和 `training_metrics.json` 保存分片核验和逐步训练指标。

## 教师交付时的结果

按[教师交接入口](step100-120-short-sft-teacher-handoff.md)与种子包里《教师模型完整指令》执行 64 道训练题的教师轨迹生成与独立验收，**64/64 全部通过五道门审阅**，初次导出 64 行含工具消息的 SFT 中间数据。16 道验证题未触碰，留待评估侧。

| 指标 | 数值 |
| --- | --- |
| 执行候选题 | 64（每题 1 条候选，sample_id=s1） |
| 独立通过 | 64 |
| 待审 / 失败 | 0 / 0 |
| 工具轮分布 | 0 轮×1（澄清题）、2 轮×28、3 轮×21、4 轮×14 |
| 工具调用总数 | 372（同轮至多 4 个并行） |
| 单条耗时 | min 0.199s / mean 0.661s / max 1.6s（真实执行墙钟） |
| 逐条工具计划执行耗时之和（含工作区准备） | 42.274s |
| 报告产物 | 12 份（reports/*.md，随轨迹归档） |
| 参考 SQL 重放 | 204 条训练侧参考查询全部与期望行匹配 |
| 重做 | 19 题一次重做（其中 task_000081 两次），旧轨迹与日志归档 |

## 环境与口径

- 使用本地种子包 `data/step100-120-short-sft-seed/sandbox/sft/20260628_v15/`，未接入服务器。`logistics.sqlite` 与 `schema_dictionary.md` 的 SHA-256 与 manifest 一致（`6d9c90cb…` / `4a37e350…`）。
- 每题独立工作区（`teacher_run/workspaces/<task>/<sample>/`），数据库副本 chmod 只读；`/workspace` 由运行器映射到工作区绝对路径。
- 工具适配层保留 pi 真实参数与原始返回：bash（Git bash + Anaconda sqlite3 3.41.2，`-header -csv` 只读查询）、read（offset/limit，2000 行/50KB 截断）、write/edit（限工作区内）。
- 训练轨迹只以原 prompt 开头；teacher_brief、参考 SQL 与审核结论均留在外部记录，未进入学生输入。

## 生成与审阅流程

1. 运行器 `teacher_run/runner.py` 按题执行工具轮计划（`teacher_run/plans/`），真实输出与期望值逐条比对，失败即留档不入候选。
2. 审阅准备 `teacher_run/review_prep.py` 程序化重放 `train_review.jsonl` 的 204 条参考 SQL，生成逐题证据包 `teacher_run/review_packs/`。
3. 独立审阅由 7 个独立审阅代理分 4 个初审批次（各 16 题）+ 2 个复审批次（10/9 题）+ 1 个终审（1 题）完成，审阅者身份与教师模型不同；逐题核对 evidence / semantics / deliverable / efficiency / clean_input 五道门，记录在 `reviews.jsonl`（64 行 accept）。
4. `check_episodes.py --split train --episodes episodes.jsonl --reviews reviews.jsonl --export accepted_train_sft.jsonl` 结构校验 0 错误，导出 64 行。

## 重做原因归类（首轮 19 题驳回）

- 合同分组缺失：时长题未用 <=24/(24,72]/>72/缺失 的 SQL 边界分组（047/066/138/194/197/294），或逐期样本量/有效数/均值未展示（081/155/219）。
- 证据未落工具输出：日界未查询验证（047/294）、记录 ID 或表规模/队列重叠断言无查询支撑（066/107/115/241/009）。
- 关联键错误：026 用可空展示列 waybill_no 关联事件得空集，改按真实外键 fact_waybill_id 后事件/货损均存在，并补 72h 描述阈值口径。
- 合同维度缺失：239/285 跨域键覆盖与体积分桶、292 产品/服务维度、212 温度范围/缺失与故障分类、245 severe⊆delay 校验、164 期间编码计数（29 非 30）、030 报告备注计数笔误。

重做均从干净会话重新执行，首轮被驳回轨迹与日志存于 `teacher_run/redo_audit/`，未删除失败记录拼接轨迹。

## 交付物（本地，种子目录整体在 .gitignore 中）

路径均相对 `data/step100-120-short-sft-seed/`：

- `episodes.jsonl` — 64 条真实执行候选轨迹（task_id、split、sample_id、teacher_model、run_id、database_sha256、elapsed_seconds、messages、artifacts）。
- `reviews.jsonl` — 64 条最终审阅记录，含 60 条通过与 4 条排除。
- `accepted_train_sft.jsonl` — 当前 60 条通过样本（messages+tools），供训练格式转换。
- `run_summary.json` — 覆盖、轮数、调用数、耗时、重做清单与逐题状态。
- `teacher_run/artifacts/` — 12 份报告正文；`teacher_run/run_logs/` — 逐题真实调用、参数、返回、耗时与期望比对；`teacher_run/plans/`、`teacher_run/review_packs/`、`teacher_run/redo_audit/` — 计划、证据包与重做审计。

## 后续

- 导出 JSONL 进入训练前仍需按实际训练器聊天模板与 loss mask 适配（同轮多调用语义保留）。
- 验证侧 16 题由评估侧独立生成参考答案并按同配置对照基线，衡量业务正确率与整批等待时间；本次未生成验证侧内容。
- 学生训练在独立验收之后另行启动。
