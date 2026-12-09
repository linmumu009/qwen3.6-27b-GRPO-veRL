# Step 100→120 短轨迹 SFT 教师生成运行记录（2026-12-09）

## 结果

按[教师交接入口](step100-120-short-sft-teacher-handoff.md)与种子包里《教师模型完整指令》执行 64 道训练题的教师轨迹生成与独立验收，**64/64 全部通过五道门审阅**，导出 `accepted_train_sft.jsonl`（64 行，含工具消息的 SFT 中间格式）。16 道验证题未触碰，留待评估侧。

| 指标 | 数值 |
| --- | --- |
| 执行候选题 | 64（每题 1 条候选，sample_id=s1） |
| 独立通过 | 64 |
| 待审 / 失败 | 0 / 0 |
| 工具轮分布 | 0 轮×1（澄清题）、2 轮×28、3 轮×21、4 轮×14 |
| 工具调用总数 | 372（同轮至多 4 个并行） |
| 单条耗时 | min 0.199s / mean 0.661s / max 1.6s（真实执行墙钟） |
| 整批执行耗时 | 42.274s |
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
- `reviews.jsonl` — 64 条独立审阅记录（reviewer、verdict、五门 checks、evidence_ref）。
- `accepted_train_sft.jsonl` — 校验脚本导出的通过样本（messages+tools）。
- `run_summary.json` — 覆盖、轮数、调用数、耗时、重做清单与逐题状态。
- `teacher_run/artifacts/` — 12 份报告正文；`teacher_run/run_logs/` — 逐题真实调用、参数、返回、耗时与期望比对；`teacher_run/plans/`、`teacher_run/review_packs/`、`teacher_run/redo_audit/` — 计划、证据包与重做审计。

## 后续

- 导出 JSONL 进入训练前仍需按实际训练器聊天模板与 loss mask 适配（同轮多调用语义保留）。
- 验证侧 16 题由评估侧独立生成参考答案并按同配置对照基线，衡量业务正确率与整批等待时间；本次未生成验证侧内容。
- 学生训练在独立验收之后另行启动。