# PI v8 验证超时诊断

## 运行中的单机任务

已启动的 Ray 进程会复用加载过的 Python 模块。替换磁盘文件无法可靠更新所有进程。可在同一容器中单独运行标准库脚本 `scripts/observe_pi_v8_validation.py`，只读 vLLM 的本机 `/metrics` 和 FullyAsyncRollouter 日志。监控进程随容器退出，训练进程不依赖它。

先确认本次运行的 HTTP 监控端口和 `worker-*-<rollouter-pid>.out`。使用运行目录下单独的私有子目录，避免将日志放进验证文件目录。下面的变量依次指向脚本所在目录、当前容器内的日志、端口和独立输出目录。

```bash
python3 -ISB "$observer_dir/observe_pi_v8_validation.py" \
  --rollouter-log "$rollouter_log" --port "$metrics_port" \
  --output "$diagnostics_dir/probe.jsonl" --once
```

确认探测行有 `generated`、`running`、`waiting`、`first_tokens` 和 `finished`，再以独立进程运行同一命令，去掉 `--once` 并将输出文件名改成 `engine.jsonl`。同一文件只允许一个写入进程。在同目录创建 `engine.stop` 可单独结束监控。日志被替换或截短、连续十次采集失败、输出达到 128 MiB 时也会退出。脚本只适用于单引擎，拒绝合并多引擎的同名指标。

- 每秒检查一次验证标记。平时约每分钟采集一次，验证中约每 5 秒一次，批次切换时立即采集。每行的 `ts_ns` 为采样时刻的 Unix 纳秒，`monotonic_s` 用于计算间隔。标记时间有日志写出和轮询延迟。
- `events` 逐项给出事件、策略步和从 1 开始的批次号。仅把同一 `step`、同一 `batch` 且 `active=true` 的连续采样相减。遇到 `unavailable`、进程重启、计数回退、长时间缺采或批次边界时重新起算。
- `generated` 是全引擎累计生成量，包含尚未结束的请求。`finished_tokens` 来自完成请求的计数器。`first_tokens` 和 `ttft_seconds` 是观测到首个 token 的次数和累计首 token 等待时间。仅在前者增量大于零时，两项增量之比才是该时间段的平均首 token 等待秒数。`end_abort` 是引擎的终止原因计数，不能用它推断客户端取消是否成功。
- 对照验证 JSONL 的题序和实际批大小。单机默认每批 16 题，200 题的末批为 8 题。若只剩一条超时、连续多次仅有一个运行请求且没有新首 token、完成或排队记录，可用生成量增量辅助判断这一时段是否仍在解码。并发、抢占或异步训练流量会影响判断。批次采样没有请求 ID，不能直接分配给某道题。

## 新启动或恢复的任务

使用本版本的 `run_pi_v8_grpo_single_host.sh --full` 和新的私有 veRL 工作副本。启动器在已有取消补丁之后校验并插入诊断代码。仅验证轨迹写逐请求日志。原采样参数、工具、奖励、超时时限和模型选择规则保持不变。

1. 在 `validation/<step>.jsonl` 筛选 `trajectory_timeout=true`。用 `step`、`gts.task_id` 和 `request_id` 关联 `validation_diagnostics/requests-*.jsonl` 中的 `step`、`task_id` 和 `request_id`。日志按进程分文件，合并后按 `ts_ns` 查看。每次物理调用有单独的 `physical_id` 和从 1 开始的 `attempt`，重试也计入，不能将它等同于工具轮数。
2. 事件依次覆盖 `trajectory_start`、`dispatch`、`server_start`、`first_output`、每约 10 秒的 `progress`、`server_end` 或 `server_exception`，以及正常返回时的 `client_received`。首个输出前也会有心跳。服务事件中 `tokens` 只统计当前物理请求。日志不保存提示词、输出原文、token ID 或工具参数。
3. `sent_ns`、`received_ns`、`first_output_ns` 和 `last_output_ns` 为本机观察到相应事件的 Unix 纳秒。首末输出指收到含新 token 的输出块。引擎另提供 `engine_monotonic_s` 内的排队、调度、首末 token 单调时钟值，单位秒。只在同一时钟内求差。缺失值为 null，缺少首个输出时可能还没有内部调度时间。仅在累积流式输出模式下可细看 token 增量，最终一次性输出时无法还原内部过程。
4. `trajectory_abort_start_ns` 和 `trajectory_abort_end_ns` 标记客户端取消时段。`trajectory_abort_acknowledged_count` 只代表拿到了回复。另查 `trajectory_abort_aborted_count`、`trajectory_abort_completed_before_count`、`trajectory_abort_retry_exhausted_count` 和 `trajectory_abort_error_count`。取消时读到的活跃请求 token 数单列在 `trajectory_timeout_active_generation_tokens`。部分版本无法读到计数也会返回 0，应交叉检查进度事件。已有的整条轨迹部分生成量包括之前轮次，不能再叠加活跃请求数。

若 `tokens` 持续增长，先查生成是否过长。`repeated_4gram_fraction_128` 是最近 128 个可用 token 中重复四元组占比，只提供线索。若心跳持续但 token 长时间不增长，结合排队、抢占和其他请求的进度检查服务。若服务记录结束而客户端未收到返回，核对终止时点和传输。若心跳本身缺失，先排除事件循环阻塞、写入失败和日志缺失，保留原因未知。
