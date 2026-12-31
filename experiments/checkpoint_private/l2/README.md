# 仅对私有整型分配和写入分流的 Level2 归因

[预登记](../plan.md) · [复算入口](analyze.py) · [源文件与提交映射](ingest.py) · [计算与通信](review.py) · [逐帧定位](windows.py) · [调用与逐流统计](audit.py) · [区间计费](costs.py) · [反例](test_windows.py)

B 开启 D + R，P 在同一版本上增加私有整型分支调度。采集顺序是 db → dp 与 d2p → d2b，卡 6、7 各取第 4–6 步。本分析检查调度、时间线和物理提交，不能替代数值审计、无 profiler 窗口、独立造数归因或 Level0。

## 复算

在实验根目录使用 Python 3.11 及以上版本，只依赖标准库。由采集日志取两个 SHA-256，默认核验 preview.tgz 和 refs/traces.sha256。也可用 `--archive` 和 `--manifest` 分别传入原件。

```bash
python -B -X utf8 l2/analyze.py --manifest-sha256 "${MANIFEST_SHA256:?}" --archive-sha256 "${ARCHIVE_SHA256:?}"
python -B -X utf8 l2/analyze.py --manifest-sha256 "${MANIFEST_SHA256:?}" --archive-sha256 "${ARCHIVE_SHA256:?}" --check
```

首条在新的 l2/replay 下写入 CSV、summary.json 和 results.sha256。若失败，保留原目录，用 `--out l2/replay2` 等新目录复核。结构异常写入 issues.csv，退出码为 2。第二条在内存中重建结果并与已有文件逐字节比较。

```bash
python -B -X utf8 l2/test_windows.py
python -B -X utf8 l2/analyze.py --self-test
```

单测使用内存构造的时序检查事件缺失、先后颠倒、错流、额外提交、序列变化及物理数量异常。历史自测在同级 Qwen3-MoE-Infra67-scratch 读取已封存的原始包、清单和旧表，目录移位可用 `--history`。只选择历史 db 与 d2b 两序的 B，两卡共 336 帧。核验原表 submitted、steps、intervals 和 counts 每一列，重建前后窗口。两种自测均不生成候选实测结果。

## 分析顺序

1. 检查两个外部摘要和 24 份文件各自的摘要，每次每卡同时要求 trace_view.json、kernel_details.csv、step_trace_time.csv 各一份。按 connection_id 回溯 CANN，在同一线程找到外层 Dequeue，经 correlation_id 配对 Enqueue。按开始时刻、流和任务号双向匹配计算核，名称须一致，时长差不得超过 1 ns。
2. 从关联号、CANN 启动次序和设备开始时刻还原原流与私有流的提交顺序。独立核对重算流，每步 2,688 核。要求主辅流合并签名与原逻辑顺序相同，核对核名、类型、执行核心、块数、混合块、输入输出形状、格式、dtype 和非事件队列位置。主流固定 47，按实际核归属识别辅助流和重算流。不得通过在预定位置补核还原序列。
3. 每步以 Cumsum 定位 28 帧，逐帧核对连续 19 核。仅 P 的 Range 及 ScatterElements 允许进入私有流，每步 56 核。LinearIndex、ScatterElementsV2、FloorDiv 与首次 Gather 均在主流。排序末次转换、FloorDiv、前缀和后的转换之后，各要求出现对应的主流记录。分流前要求一次辅助流等待，写毕后有一次辅助流记录与一次主流等待，随后才可在主流读取结果。以入队位置、设备流与时间边界核对依赖。实际事件对象身份及内存别名仍依赖实现守卫和审计，trace 本身不足以证明。
4. 跨臂要求非事件队列、消费、关联发射、通信调用及各流通信任务、非计算非事件任务与逻辑计算序列相同。还核验 19 条含采样边界的通信、各次 AllGather 的切片、卡 7 输入暂存和原写入。每步 P 要求多 56 个物理等待及对应 API，至少多 112 条功能记录。额外记录、销毁及没有可见硬件任务的等待 API 单列。逐步校验物理任务差只来自事件，入队差只来自事件和销毁。同臂的 BB、PP 额外检查实际逐流任务、事件位置和 ATen 外层序列。跨臂完整 ATen、原始队列及逐流物理任务允许变化，详列差异。不能把这一项写成同流同提交量的单笔提速。
5. 尾窗从第二次 GroupedMatmul 结束到第二次 Gather 启动。按主流前后依赖检查边界，逐帧分解 Range 与私有写的实际用时、位于尾窗外的时间和尾窗内剩余间隔。整步计算核并集独立由 kernel_details.csv 计算，另给 trace 并集。每卡每序先取各自三步均值，节时为 B 减 P。判据要求四行尾窗均缩短，且整步并集均缩短超过 7.6 ms/步。局部重叠不可与整步相加。

## 查看表格

| 数据 | 说明 |
| --- | --- |
| summary.json、pairs.csv、deltas.csv | 结构通过情况、双序逐卡平均和逐步差值。仍需另查吞吐门槛 |
| checks.csv、differences.csv、count_changes.csv、aten_scopes.csv | 逐项相等性、首个差异、原始队列和 ATen 记录变化。只在外层统计中折叠同名嵌套，原始计数保留 |
| submitted.csv、counts.csv、physical.csv、stream_windows.csv、event_changes.csv | 实际发射、逐步队列及事件、逐流设备任务、差值。physical 包含 profiler 控制项，逐步 physical_without_profile 排除三类控制项 |
| communication.csv、staging.csv、streams.csv、steps.csv | 通信和暂存位置、流与核签名、整步核并集及采样窗口。此处 Free 只用于 Level2 诊断 |
| coverage.csv、events.csv、links.csv、placement.csv | 依赖两端的任务、主机和设备时间戳、关联号、迁移位置。slot 从零开始，表示之前的非事件入队数 |
| frames.csv、intervals.csv、means.csv、window_costs.csv、contributions.csv | 原始帧、逐步汇总、逐卡均值、窗口分解与守恒 |
| latency.csv、step_latency.csv | 每个目标角色及整步的入队、排队、服务和 API 分位数。P50 取中位，P95/P99 向上取整取秩，保留最大值 |

外层及内层准备时间只量同线程包住整笔入队的最外、最内 ATen 起点到入队起点。无匹配时不计入样本，不能当作描述符或 workspace 的独占耗时。排队时间保留出队起点减去入队终点的符号。消费到 API 起点和 API 自身时长均包含在服务时间内。一个队列项可发射多核，按核列出的主机时长不能相加。
