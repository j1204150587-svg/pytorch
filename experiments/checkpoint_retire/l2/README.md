# 双卡 S 与 U 同序核验

[协议](../plan.md) · [改动与守卫](../DEVELOPMENT.md) · [入口](analyze.py) · [同序要求](base.py) · [事件与分流](audit.py) · [读取导出](ingest.py) · [窗口](windows.py) · [设备与通信](review.py) · [重叠分解](costs.py)

以原 scratch 和 epoch 分析工具为基础，当前目录包含复算所需的全部 Python 模块，使用 Python 3.11 以上标准库。两臂均开修补版 SCRATCH、关闭 EPOCH，U 在 S 上开启提前退出。两臂要求相同的物理提交、流和事件位置。没有删减事件的预期。

## 复算

在实验根目录执行，摘要值取自本次采集日志。默认读取 preview.tgz 与 refs/traces.sha256，也可分别用 `--archive` 和 `--manifest` 指定原始文件。首次运行只写新目录 l2/replay，第二次逐字节校验。需要保留首次失败时，使用新的 `--out l2/replay2`。

```bash
python -B -X utf8 l2/analyze.py --manifest-sha256 "${MANIFEST_SHA256:?}" --archive-sha256 "${ARCHIVE_SHA256:?}"
python -B -X utf8 l2/analyze.py --manifest-sha256 "${MANIFEST_SHA256:?}" --archive-sha256 "${ARCHIVE_SHA256:?}" --check
```

正序 ds、du，反序 d2u、d2s，每次两个 rank，各有 trace_view.json、kernel_details.csv 及 step_trace_time.csv，共 24 件。拒绝额外、缺少和重名成员。卡 6、7 分开核对第 4–6 步。比较 SU、US 两序和 SS、UU 两次重复。耗时节省为 S 减 U，计数变化为 U 减 S。

[本地自检日志](self_test.log)可用 `python -B -X utf8 l2/analyze.py --self-test` 复核，默认读取同级 Qwen3-MoE-Infra67-epoch/bs_l2，也可传入 `--history`。只读取历史修补版 S 的 cds 与 cd2s，核对两卡共 336 帧、窗口分解和任务序列。另对内存中的事件位置、逐流任务、非销毁队列、发射与事件、外层 ATen 签名分别删除首项，检查五个反例均被拒绝。自检不写正式复算结果，未测试新 U 的真实 NPU 运行。

## 判定

1. [读取器](ingest.py)按连接号和队列关联号还原 enqueue、dequeue、同线程 CANN 调用、实际硬件任务。设备端 kernel_details 按时间、流及任务号双向匹配。检查形状、类型、布局、块数、混合块、重算与主流的核顺序、通信调用和通信任务。每卡三步须有 19 笔含边界的集合通信。
2. 逐步比较每条流上的全部任务及其所在非事件入队位置，同时独立比较去掉事件后的任务。保留完整事件 API 序列、流号和非事件位置，无可见硬件等待时以 −1 标记。每个记录与等待 API、每条流的物理记录与等待数、非事件工作数变化均应为零。主机端异步 destroy_event 单列，入队总数差须完全由销毁项解释，剔除销毁后的入队与服务序列仍须相同。
3. 每帧通过 19 个核定位两次输入等待与两次汇合。主流在排序后 Cast、FloorDiv、前缀和后 Cast 的记录以及辅助流在 Range 前的等待均须保留。还核对首次跨流发布、两次汇合的物理先后以及启用流。不提供跨调用的事件句柄，事件配对根据顺序和时序推断，私有分配安全另由守卫核验。
4. 保留所有外层 ATen，包括无入队调用。按同线程区间识别同名嵌套，外层名称与所覆盖的非事件入队范围须相同。原始 ATen 序列在重复臂 SS、UU 中须相同。S 与 U 的嵌套分派数量允许不同。前向可见模式区间及并集单独报告，区间包含内部算子，不直接计为 CPU 开销。

先查看 summary.json、checks.csv 与异常时生成的 issues.csv。结构失败返回 2。su_us_fewer_mode_spans 和 su_us_kernel_union_shorter 分别检查两序两卡的可见分派区间数和设备核并集是否均下降。训练侧开关命中与数值、主机 PMU、双向计时及 Level0 各自独立判定。

| 文件 | 内容 |
| --- | --- |
| submitted.csv、counts.csv、event_changes.csv、physical.csv、stream_windows.csv | 三步实际提交、逐步差值、物理流、带事件和去事件签名 |
| links.csv、events.csv、coverage.csv、communication.csv、staging.csv | 帧内任务、事件关系、集合通信与暂存 |
| aten_scopes.csv、differences.csv、count_changes.csv | 外层及嵌套统计、首个序列差异和计数变化。无差异时省略空表 |
| steps.csv、means.csv、pairs.csv、deltas.csv | 单卡逐步、三步均值和两序节时。Free 占比为同卡 ΣFree / ΣStage |
| intervals.csv、window_costs.csv、contributions.csv | 首尾窗口及重叠分解。各项不可直接拼成吞吐 |
| latency.csv、step_latency.csv | 按角色或步的主机及设备延迟，单位 µs。p50 为中位数，p95、p99 取向上取整的次序统计量，排队时间保留符号 |
