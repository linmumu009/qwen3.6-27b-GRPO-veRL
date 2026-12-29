# PI 04 · Qwen3.6-27B 从 SFT Step 15 开始的 GRPO 训练

**Step 50 是本轮最佳检查点。** 在固定的 04 主验证集上，起点答对 147/200，Step 50 答对 158/200，最终 Step 196 只答对 51/200。原 01 验证集对应为 151、169、117 题。两套验证集各 200 题，每题每次采样一次。按 04 的严格正确率选优，01 只作对照。

[原始数据与沙箱](inputs/) · [训练配置](configs/) · [逐批与逐题记录](metrics/) · [全部图片](figures/) · [校验清单](SHA256SUMS)

本次运行 `pi04-step15-shared16-20261225-01` 于 2026 年 12 月 25 日在五号机启动，12 月 29 日 06:11（北京时间）结束。200 个采样批次覆盖 800 道训练题，实际参数更新 196 次。下方横轴的 Step 0 指经过轨迹 SFT 的 Step 15 起点。

## 验证结果

![两套验证集严格正确率，04 从最佳 79% 降至 25.5%，01 从 84.5% 降至 58.5%](figures/accuracy.png)

04 在 Step 50 做对的 158 题中，有 112 题到最后未通过，其中 64 题超时、29 题未通过 JSON 或单行格式检查。另有 5 题从未通过变为通过，净减少 107 题。上述分类来自原评分器，未做人工改判。

![每题平均工具轮数，04 在 Step 50 为 2.59 轮，在 Step 196 为 2.64 轮](figures/rounds.png)

![每题每轮平均工具调用数，04 从 2.09 变为 2.12，01 从 1.55 变为 1.47](figures/parallel.png)

04 的并行调用数均值变化很小，但使用过工具的题从 190 道降到 141 道。最后有 26 道超时题没有完成任何工具调用。这些题计入轮数和耗时的平均值，无法定义每轮调用数，因此不进入第三张图的分母。

![每题平均推理耗时，04 从 234.3 秒增至 465.7 秒，01 从 86.7 秒增至 151.7 秒](figures/seconds.png)

04 的超时数从 9 增到 85，平均耗时增加 231.5 秒。只看两次都正确的 46 题，平均耗时从 140.2 秒变为 138.6 秒。全体与共同正确子集的结果不同，不能据全体均值推断每种解法都变慢了。

图表数据见 [42 行验证汇总](metrics/validation_steps.csv)和 [8,400 条逐题记录](metrics/validation_tasks.csv)。按 `dataset + step + task_id` 配对。严格正确率分母包含 FAIL 和 UNKNOWN。工具轮数仅计算发起工具调用的助手轮。并行度先逐题计算调用次数除以工具轮数，再取非零轮题目的算术平均值。`observed_tokens` 是原日志观测值，超时在途生成另见 `timeout_active_tokens`，不能把缺失或占位零值当作模型完全没有生成。

## 训练过程

![200 个采样批次的策略损失、KL 损失和梯度范数](figures/training.png)

- [200 批训练指标](metrics/training_batches.csv)包含策略更新前后版本、策略损失、总损失、KL、梯度范数、学习率、裁剪比例、显存、吞吐量、队列等待和阶段耗时。第 24、65、95、98 批无混合组，跳过更新。第 9、10、200 批只保留了部分更新日志，策略损失和梯度可查，缺失的 KL、总损失等保持空白。
- [800 个训练组](metrics/training_groups.csv)中，541 组参与更新，214 组全对、24 组全错、21 组因证据或门控问题跳过。每批 4 题，每题尝试 12 条，按 Fastest-K 选 8 条。入选样本中 4,625 条 PASS，1,750 条 FAIL，25 条 UNKNOWN。入选集的正确率受速度筛选影响，不能当作独立验证结果。
- [6,400 条入选样本](metrics/training_samples.csv)中，4,328 条有有效动作。用 `task_id` 关联题库，`sample` 是同题入选记录的顺序号。`judge_mask` 表示单条判分是否可用，实际参与更新还要看 `active_tokens`。这里只收录原记录可核验的数值与原因码，未补造被取消的 4 条候选。
- 200 批训练阶段耗时合计约 25.8 小时，包括队列等待约 19.8 小时。21 次双验证累计约 48.4 小时，从本步首个请求开始计至结果写完。汇总表的 `validation_minutes_both` 在两套验证行中重复，只能按 Step 计一次。两项合计不含启动、恢复间隔等全部墙钟开销。
- 训练前 50 批和最后 50 批，有记录的平均 KL 损失从 0.00090 增到 0.07034。因生成预算耗尽而进入训练的失败样本从 4 条增到 127 条。两段题目不同，这些数字不能单独证明退化的成因。

## 数据和答案

下列内容是已授权公开的合成数据。验证答案已随档案公开，后续独立盲测应另设未公开的留出题。训练只使用 04 训练集。

| 数据 | 原始文件 | 题面任务段、字段、答案与已有 SQL |
| --- | --- | --- |
| 04 训练 · 800 题 | [train.parquet](inputs/train.parquet) | [train.csv](inputs/train.csv) |
| 04 主验证 · 200 题 | [validation04.parquet](inputs/validation04.parquet) | [validation04.csv](inputs/validation04.csv) |
| 01 原验证 · 200 题 | [validation01.parquet](inputs/validation01.parquet) | [validation01.csv](inputs/validation01.csv) |
| 实际合并验证 · 400 题 | [validation.parquet](inputs/runtime/validation.parquet) | [分组及任务摘要](inputs/runtime/validation_groups.json) |

完整系统消息、用户输入、工具约束和判分字段保存在 Parquet 中。将 `reward_model.ground_truth.payload_json` 解析为 JSON 可读取 `expected` 和 `delivery`。04 的 950 道查数题含 `gold_sql`，50 道超范围题要求直接拒绝。01 原包给出期望值和字段契约，没有逐题参考 SQL。CSV 只摘录用户消息的任务段，输入模型仍使用 Parquet 的完整 `prompt`。

[下载合成沙箱](inputs/sandbox.zip) · [快照对应关系及校验值](inputs/manifest.json) · [工具定义](inputs/pi_tool_schema.json) · [运行配置](inputs/pi_workspace_tools.yaml)

压缩包内有 5 个 SQLite 快照和 4,110 份 Markdown 资料，包含字典与业务文档。还原时按清单建立 1,000 个逐题数据库硬链接，实际请求仍用独立工作区。不要直接在共享底库上写入。01 使用原有快照目录。

## 环境与配置

原训练器输出的 [r3 初始配置](configs/r3.json)和 [r4 从 Step 10 恢复的配置](configs/r4.json)分别对应批次 1–10 和 11–200。[来源校验值](configs/provenance.json)记录输入、原日志摘要和保留的检查点编号。模型权重、Adam 状态、原始服务日志及模型生成全文不在本目录。后续每题 32 次的[人工标注采样](../../docs/pi04-human-20261229.md)独立运行。

- 五号机 8 张双芯片卡共 16 芯片，训练 TP4、PP2、CP2，推理 TP4、DP4，全卡交替调度。冻结 SFT Step 15 作为参考，Actor 侧 low_var_kl 系数 0.001，Adam 固定学习率 5e-8，严格二元奖励，未开启额外长度扣分。
- 采样温度 0.6，top-p 0.95，最多 12 轮工具、每轮最多 15 次调用。训练累计生成预算 4,096 token，验证不套用训练预算。单题超时上限 900 秒。验证在起点、每 10 次实际更新及最后一次更新后执行。
- Step 50 和最终 Step 196 在服务器保留权重、优化器和进度。Step 130、180、190 为变化检查点。详见[原训练记录及恢复说明](../../docs/pi04-grpo-20261225.md)、[启动脚本](../../scripts/run_pi04_shared_host.sh)、[奖励入口](../../llin_verl/pi_v8_reward.py)和 [04 证据核验](../../llin_verl/pi04_evidence.py)。

## 校验与还原

在仓库根目录执行。以下操作均为离线校验，不启动模型。使用 Python 3.11、PyArrow 23.0.0、PyYAML 6 和 Pillow 12 验证。还原目录必须是新目录，所在文件系统需支持硬链接。

```bash
python experiments/pi04-step15-20261225/verify.py
python experiments/pi04-step15-20261225/bundle.py restore outputs/pi04-replay
python scripts/check_pi04.py --bundle outputs/pi04-replay/bundle
```

[verify.py](verify.py) 核对文件 SHA-256、题号互斥、样本与批次、更新版本和四项验证指标。[bundle.py](bundle.py) 校验还原后的原始沙箱，按 04、01 的顺序重建合并验证集，逐行比对后使用归档的原始字节。参考回放已验证 950 个查数正例和 50 个拒绝正例。所有实验结果均来自原训练日志。

在需要重新绘图时运行 `python experiments/pi04-step15-20261225/figures.py`。非 Windows 环境通过 `PI_FONT` 和 `PI_BOLD` 指定中文字体。持有原始运行目录时，可用 [export_metrics.py](export_metrics.py) 将该目录和独立输出目录作为两个参数，重新提取数值记录和配置。需保留验证文件的原始修改时间。
