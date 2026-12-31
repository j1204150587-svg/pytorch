# 首个反向节点之后启动重算的 Level2 复算

[预登记](../plan.md) · [命令入口](analyze.py) · [原始记录读取](ingest.py) · [设备区间及签名](timeline.py) · [事件用例](test_timeline.py)

B 为 D + R，N 在同一文件上开启 `TORCH_NPU_CKPT_FIRST_NODE`。本目录只处理已有导出文件。所有核编号均从 0 起，仅用于离线对齐。以下命令在 firstnode 根目录运行，需 Python 3.11 或更高版本，仅用标准库。

## 复算命令

从同一轮 `sample.out` 中取 `preview.tgz`、`refs/traces.sha256` 的两个 SHA-256，分别替换命令里的 ARCHIVE_SHA256 与 MANIFEST_SHA256。首跑生成 `l2/replay/`，已有输出时按第二行逐字节核查。若采集的目录名改变，四个参数按 B 正序、N 正序、N 反序、B 反序提供。

```text
python -B l2/analyze.py --runs db dn d2n d2b --archive preview.tgz --manifest refs/traces.sha256 --archive-sha256 ARCHIVE_SHA256 --manifest-sha256 MANIFEST_SHA256
python -B l2/analyze.py --runs db dn d2n d2b --archive preview.tgz --manifest refs/traces.sha256 --archive-sha256 ARCHIVE_SHA256 --manifest-sha256 MANIFEST_SHA256 --check
```

原始包需含 4 臂 × 2 卡 × 3 文件，分别为 trace_view.json、kernel_details.csv、step_trace_time.csv。逐文件校验 SHA-256，流式读取不落盘。另选输出时用 `--out l2/新目录`。文件缺失或时序无法还原会报错，已完成解析但结构不一致时保留 issues.csv 并返回 2。结构通过只表示字段及事件符合预期，入围仍取决于预登记的诊断和独立吞吐。

## 如何读结果

1. `counts.csv` 和 `count_deltas.csv` 按入队所属 ProfilerStep 统计每步任务量，后者为候选减对照。用 correlation_id 找到出队，在同一消费线程的服务区间内定位 CANN API，再用连接号对应硬件任务。异步销毁单独计数。跟踪的物理任务包含通信流及事件，剔除 profiler 的三类控制任务。每张卡第 4 步多一个边界集合通信，核数也可能与后两步不同。
2. `signatures.csv`、`streams.csv` 和 `checks.csv` 核对每步非事件队列、CANN 调用、计算核及每条流的物理任务顺序。核签名含类型、形状、格式、块数、混合块数及所属非事件任务序号。通信包含集合通信形态和各流子任务。通信子任务及 ATen 名称序列按三步合计检查，签名行标为 step 0。额外核对扣除定位出的新增事件后原始队列、API 与硬件任务顺序，包括原有事件。队列忽略异步销毁。BN、NB、BB、NN 均需相符。
3. `frames.csv` 包含每卡每步全部 28 次重算，核验前向就绪等待、主流回压标记、重算完成记录及主流汇合。历史 B 的 28 次就绪等待均有入队与 ACL 调用，只有首次出现可见的 EVENT_WAIT。N 预期主流增加 28 个记录，均位于主流 #4 与 #5 之间。后一帧辅助流重算首核前增加等待，末帧记录没有后继使用者。物理任务共增加 55 项。导出不提供事件句柄身份，记录与等待按提交位置、流和完成时间对应。
4. `transitions.csv` 将第 j 段主流反向和第 j+1 段辅助流重算配成一对，每步 27 对，共 648 对。每步用主流 168 个 GroupedMatmul 中后 112 个确定 28 个反向起点。检验相邻间距 173 个核和辅助流 28 × 96 个核。每对测量主流 #0–4、#0–22 与 #23–172，及更细的互斥片段。前两个区间嵌套，不可相加。`scatter_cover_ms` 为辅助 #81 与主 #21、#22 交集，`old_collision_ms` 为辅助 #87 与主 #45–46、辅助 #92 与主 #67–68 的交集合计。矩阵按 AI_CORE、MIX_AIC 分类。交集刻画并发，无法单独量化争用造成的损失。
5. `steps.csv` 汇总 27 对，`means.csv` 取三步均值。各段 ms 数字为每步合计，除以 27 得每对均值。`lead_ms` 为主流段末减辅助流末，负值表示辅助流更晚。`min_lead_ms` 在逐步表为单步最小余量，在均值表为三步最小余量的均值，`minimum_lead_ms` 为三步内单对最低值。完整 `union_ms` 对两条流所有非通信计算核按原始 CSV 纳秒时间求并集，另用 trace 做独立复算。`pair_union_ms` 逐对取并后求和，`outside_pairs_ms` 只给出与整步并集的残差。不同帧对如有时间交叉，不把残差解释为独立阶段。Level2 的 Free、Stage、Computing 只作诊断。
6. `deltas.csv` 与 `pairs.csv` 分别给出逐步和每组均值差。所有 saved 字段为对照减候选，BN 与 NB 都按 B − N。若入口变短且尾部变慢，按整步并集判断是否抵消。两卡两序各自三步平均并集缩短须严格超过 7.6 ms 且主流 #0–22 合计缩短。另核查 `summary.json` 的结构结果、覆盖保留比例和最小余量。无 profiler 的端到端检查、正确性和 Level0 依照预登记单独完成。
7. `latency.csv` 按步统计入队、出队开始减入队结束的有符号间隔、消费服务及各类 API。单位 µs，P50 取中位数，P95/P99 取升序第 ceil(p × n) 个值。服务包含 API 时间，不能重复相加。

## 历史 B 自比与事件单测

```text
python -B l2/test_timeline.py -v
python -B l2/analyze.py --self-test --check
```

[历史复算](history/summary.json)使用同一工作区 `Qwen3-MoE-Infra67-epoch/bs_l2` 中两次 D + R 的原始数据。若目录移位用 `--history 路径`，从头生成时去掉 `--check` 并指定空缺的 `--out l2/history_new`。脚本校验旧包全体文件，只分析 cdb、cd2b 两臂，另两臂不纳入统计。两卡共 12 步、336 帧、324 对通过检查，且能识别七种缺失签名。[旧 BB 自比](history/pairs.csv)的计算核并集在卡 6、7 分别相差 2.011 和 7.814 ms/步。该差值说明单次诊断存在波动，不能据此认定 N 有收益。独立合成事件用例验证 28 个标记与 27 个等待，并拒绝缺等待、错误流、错位置和提前结束的等待。
