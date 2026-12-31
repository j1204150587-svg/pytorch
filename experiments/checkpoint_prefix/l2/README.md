# PREFIX 的 Level2 归因与复算

**判定对象为排序前的跨流就绪事件。** 两卡每步各 28 帧。新窗口从排序前一次 Cast 完成开始，到首次使用浮点临时写入所得频次的 Cumsum 结束。若从排序末尾开始计时，将漏掉要检验的那次排序。[实验前登记](../plan.md) · [受保护的前缀](../prefix.inc) · [入口](analyze.py) · [原件与队列](ingest.py) · [提交和通信](review.py) · [依赖与逐帧时间](windows.py) · [区间分解](costs.py) · [主机统计](audit.py)

B 保留 D+R。F 在 B 上打开 PREFIX。P 在 B 上打开 PRIVATE。J 两项都开。F 仅移动两次浮点工厂分配及一次首次写入，共四个计算核。P 仅移动整数分配与私有写的两个计算核。J 同时移动六个核。新旧实现均保留原计算，变更实际提交流和额外控制事件。不能解释为减少计算或加速单次 ACL 发射。

| --pair | 逐次运行 | 比较目的 | 候选相对对照每卡每步多出的辅助流核 | 功能性记录增量 | 等待增量 |
|---|---|---|---:|---:|---:|
| bf | db、df、d2f、d2b | 单开 PREFIX | 112 | 56 | 56 |
| pj | dp、dj、d2j、d2p | 在 PRIVATE 上增开 PREFIX | 112 | 56 | 56 |
| bj | db、dj、d2j、d2b | 两项组合直比 | 168 | 168 | 112 |

其中 bj 是组合的直接对照。它不能分别确定每个开关的收益。功能性记录由 PyTorch 的显式 Event::record 调用识别，存储管理还会发射其他设备记录。表中增量不含这些额外记录。

## 复算入口

使用 Python 3.11 以上标准库。从实验根目录执行，默认读取 preview.tgz 与 refs/traces.sha256。两个 SHA-256 均应取自采样时的独立日志。可用 --archive 和 --manifest 传入其它原件路径。--pair 默认为 bf。多次分析在独立的 --out 目录中运行，默认 l2/replay。

```sh
python -B -X utf8 l2/analyze.py --pair bf --archive-sha256 "${ARCHIVE_SHA256:?}" --manifest-sha256 "${MANIFEST_SHA256:?}" --out l2/replay
python -B -X utf8 l2/analyze.py --pair bf --archive-sha256 "${ARCHIVE_SHA256:?}" --manifest-sha256 "${MANIFEST_SHA256:?}" --out l2/replay --check
```

首条仅写新目录，拒绝覆盖。第二条在内存重建表格、summary.json 和 results.sha256，逐字节检查。不同组名须使用对应的原始归档和摘要。同一原始包包含多组时，核对包内所有文件的摘要，仅分析所选组四次运行。报告中的 sources 列出选取数量与其余核对数量。归档缺项或结构检查失败时，首次重建保留 issues.csv 并退出 2。

**结构通过和性能通过分开判断。** summary.json 中 structural_pass 验证结构。性能门槛由 device_gate_pass 给出，要求结构通过，且正反序各卡四行均满足 saved_early_ms 严格大于零、saved_union_ms 严格大于 7.6。每行取同一顺序同一张卡的第 4–6 步各自均值，节时为对照减候选。prefix_sort_frames 和 candidate_prefix_sort_ms 另列实际有无把辅助工作提前到排序期间。即使早窗缩短，若排序未被覆盖，也不能把缩短量归因于覆盖排序。还需独立检查数值、开关、无 profiler 短测与正式窗口、造数归因和 Level0。退出码 0 仅保证结构通过。

## 从 Host 到设备的核验顺序

1. 逐个核对 24 份 trace_view.json、kernel_details.csv 与 step_trace_time.csv。使用整数纳秒。按物理流、任务号和起点把核与 trace 双向匹配，核名一致，时长差不超过 1 ns。按 connection_id 找 CANN API，按同线程服务作用域关联 Dequeue，再按 correlation_id 回到 Enqueue。主流为 47，重算流按每步 2,688 核识别，其余计算流根据实测放置确定。
2. 按入队关联号、同次服务内 API 开始时间和设备开始时间，还原主流与辅助流的逻辑发射顺序。两臂逐项比对非事件队列、消费顺序、非事件关联 API、HCCL 通信及传输任务、其它硬件工作、主辅逻辑核和独立重算序列。核签名含名称、类型、执行核心、块数、混合块、形状、格式、dtype 和对应非事件提交位置。每次每卡三步还查 19 条集合通信含采样边界、AllGather 的各段及卡 7 输入暂存。每臂两次另查逐流事件位置、硬件序列与外层 ATen。双臂不要求原始逐流序列、异步销毁次数或嵌套 ATen 完全相同。
3. 以 Cumsum 为锚，核对前后连续 22 核。开头两次 Cast 分别是分数转换和用于排序的整数转浮点。sort_core 和 sort 分别指 Sort 及其输出 Cast，须来自同一入队。主流保留这两次排序计算、FloorDiv 和首次 Gather。仅 F、J 的 ZerosLike、Fill、LinearIndex、ScatterElementsV2 可在辅助流。仅 P、J 的 Range 和 ScatterElements 可在辅助流。单步每个非重算核都核对归属，不能用数量相等替代位置检查。
4. PREFIX 的主流记录必须位于排序输入 Cast 之后、Sort 之前。生产线程发射排序之后、首次浮点工厂之前向辅助流发出等待。首次写完后，辅助流记录和主流等待的主机提交均须位于首次 Gather 提交之后、Cumsum 提交之前。主流执行前缀和前必须已等到写完。若开启 PRIVATE，另查排序输出、除法、前缀和后转换的就绪事件，以及 Range 和第二次 Gather 前的两次等待。合开时查辅助流复用时序。
5. 所有功能性记录和等待同时核对同线程 PyTorch Event::record 或 Event::wait、队列槽位、服务内 API、设备流与先后顺序。生产者完成后才可记录，记录完成不晚于对应等待结束，等待结束不晚于首次依赖消费者。等待起点可以在生产者完成前。逐帧检查 PREFIX 两个来源各一次、浮点结果两次 record_stream。PRIVATE 另有一次来源与两次结果登记。每步额外物理任务须全部由记录和等待解释，额外主机入队还须核对异步销毁。未显示为硬件任务的等待 API 单独列出。
6. Trace 不提供跨 API 的事件句柄身份，也没有给出每笔 record_stream 具体的 StorageImpl、版本、地址和别名。上述时序可以揭示错流和过早读取，不能单独证明登记的对象没有被换绑。设备审计、示例守卫和当前实现的边界必须另外复核。

## 读表

| 文件 | 复核内容 |
|---|---|
| summary.json、pairs.csv、deltas.csv、means.csv | 结构、筛查、两序逐卡的三步均值、原始差值与各臂均值 |
| steps.csv、streams.csv、stream_windows.csv | kernel_details 计算核并集、独立 trace 并集、按流统计、采样窗口和 L2 Free |
| frames.csv、intervals.csv | 逐帧原始时间戳、逐步窗口、交叠、等待与服务提前量。fork_lead_us 取排序前 Cast 完成减两支最晚消费结束 |
| window_costs.csv、contributions.csv | 早窗、矩阵中段、尾窗与整个区间守恒。早窗总核时长减重叠量再加空隙。尾窗从第二个 GroupedMatmul 完成至第二次 Gather 启动 |
| placement.csv、links.csv、events.csv、edges.csv、registrations.csv、coverage.csv | 换流位置、队列与 ACL 锚点、CPU 事件、两端事件和设备依赖、跨流登记时刻与功能覆盖 |
| counts.csv、submitted.csv、physical.csv、event_changes.csv | 每步、三步、逐流的真实任务与提交数，额外记录、等待和异步销毁 |
| checks.csv、differences.csv、count_changes.csv、aten_scopes.csv | 计算与队列签名、首个差异、调用次数变化和同名 ATen 嵌套，required 表示该比较是否要求相同 |
| communication.csv、staging.csv | HCCL 的类型、数据量、算法、同步位置与输入暂存 |
| latency.csv、role_step_latency.csv、step_latency.csv | 按角色和调用阶段统计分位数、逐步峰值锚点、全部非事件和事件队列的逐步分布，单位 μs |

早窗采用 early_ms。sort_to_cumsum_end_ms 沿用历史起点，排除了排序本身。first_free_ms 从排序末 Cast 结束到前缀和初始化开始，early_free_ms 取完整新窗口。主机准备时长从同线程最外或最内 ATen 起点到入队起点，不能直接解读为描述符或 workspace 独占时间。排队取消费开始减入队结束，保留负值。服务时间包含 ACL。一个队列项发射多个核时，不把这些核重复列出的主机区间相加。P50 取中位数，P95、P99 向上取秩。区间重叠与 Level2 步时都不能直接折算端到端提速。

## 离线验证

```sh
python -B -X utf8 l2/test_windows.py -v
python -B -X utf8 l2/analyze.py --self-test
```

[六组回归](test_windows.py)包含四臂合成时序、错误事件和提交、三个配对的守恒及门槛边界。合成记录只在内存构造。第二条独立重放相邻 Qwen3-MoE-Infra67-private 的旧 B/P，可用 --history 指向原目录。比对原 steps、intervals、submitted、counts 每一列。该历史自测固定使用旧摘要，不产生 PREFIX 测量文件，性能通过标志保持关闭。

已在旧实机资料验证 24 份源文件、672 帧、672 条设备依赖和 1,008 次跨流登记，原四表一致。按排序前 Cast 结束重建，旧 P 的四行早窗相对 B 分别增加 0.648、1.208、0.883、0.982 ms/步。只有新的 F、J 运行才能检验前缀发布、浮点私有写入、对排序的覆盖和上述性能门槛。
