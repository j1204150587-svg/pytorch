# 反向兄弟分支的只读观察

本目录对应上级 [实机观察计划](../plan.md)。仪器只回答一次反向中哪些梯度贡献已经在主机侧产生，哪个节点随后执行，以及当前可见的图结构能否筛出候选。未变更调度，未增加 NPU 运算、同步或事件。带 Python 钩子的步时不可用于计算收益。

## 入口和复算

沿用原 runner 的 `inspect`，两步预热、三步观察，两次独立启动共 20 个卡步。训练进程只需要 [sitecustomize.py](sitecustomize.py) 和 [sibling_trace.py](sibling_trace.py)。其余文件供离线使用。请从包含 `probe/` 的实验目录运行以下命令。CPU 单测用 Python 3.12 和 PyTorch 2.10，实机记录的复算只需 Python 标准库。

```sh
python3 -B probe/cpu_test.py
python3 -B probe/verify.py obs1 obs2 --out evidence/sibling
python3 -B probe/verify.py obs1 obs2 --out evidence/sibling --check
```

首次生成请选择未含同名结果的新目录。单次可仅传 `obs1`。每个输入目录均须含 `rank000` 和 `rank001`，每个 rank 下有 `sibling.json` 和训练原始 `metrics.json`。不改写原始输入。`--check` 在内存重建并对全部输出按字节比较。复算还检查当前仪器和实机记录的文件 SHA-256 是否相同，请保持字节和换行符不变。训练版本、设备占用、真实开关和样本对齐另由上级 `verify_sibling.py` 核实。

[CPU 单测](cpu_test.py) 对照五步非重入 checkpoint 小图，检查每步 loss、六个输入梯度、三个分支延后汇入同一输入、挂钩清理、张量引用释放和保存值无额外解包。另测抹去算子名后候选是否不变、版本变化能否被标出，以及损坏的顺序能否被拒绝。CPU 小图的数值核验仅用于本地测试，不代表 NPU 上已验证过任何优化。

## 采样边界

- 只在 `JD_MODE=inspect` 且存在 `LOCAL_RANK` 的 `train.py` 进程启用。使用 `runpy` 先执行原 `overlay/sitecustomize.py`，保留原 checkpoint 加载器。校验训练文件、入口和 `Q67_CKPT_FILE` 的固定摘要，并确认首步真实导入的 checkpoint 文件。
- Python 3.12 的 `sys.monitoring` 只监听训练函数 `run`。第 258 行前从 `loss.grad_fn` 经 `next_functions` 遍历到达的原始反向图，装入节点 prehook 和 posthook。第 263 行前拆除，释放弱存储标识。第 292 行前记录完成步数、跳步和各步观测，以独占创建方式写入每卡文件。退出时兜底保存的未完成记录不会通过复算。
- prehook 记录节点收到的 `grad_outputs`，posthook 记录送往各后继的 `grad_inputs` 及原 `grad_outputs` 元信息是否变化。两个钩子均返回 None，不取张量值，不访问保存值。观察器只保留元信息、移除句柄和本步内的 StorageImpl 弱引用。未在原图出现的重算内部节点、引擎内部归约和 `InputBuffer.add` 均不在逐节点钩子范围内。
- 没有纳秒时间戳。所有 `pre`、`post`、`gap` 都是本次反向的回调序号或节点数。跨步、跨卡不能比较这些序号或地址标识。一次 posthook 的记录仅说明在该回调处已看到输出，不能代表所有后续钩子、引擎写入或设备工作已完成。

## 原始记录与派生表

每步 `nodes[i]` 按广度优先遍历编号，字段顺序为名称索引、前向序号 `sequence_nr`、输出边表、pre 记录、post 记录。输出边第 j 项给出目标节点编号及输入槽，目标 −1 表示空边。执行序列另存于 `order`，非负 i 表示 pre，负数 −1−i 表示 post。单次记录含回调序号、系统线程号、GraphTask 编号、梯度元信息向量、原输入元信息是否一致。

每项非空梯度含存储编号、TensorImpl 标识、布局编号、字节偏移、版本。布局表依次记录设备、dtype、layout、形状、步长、元素字节数、连续性、存储容量及 requires_grad。存储编号 0 表示无可比较的普通存储。同一 StorageImpl 在同一步内有唯一弱标识。TensorImpl 的底层标识可能复用，不能证明张量对象的生命周期。文件不保存原始地址。

|文件|用途|
|---|---|
|[verify.py](verify.py)|检查采样完整性、边的因果顺序和指标，复算下列输出|
|`summary.json`|原始文件摘要、有效卡步、候选命中与漏选、分项直方图|
|`steps.csv`|每卡每步图节点数、实际执行数、任务和线程数、窗口数、误选与并列|
|`windows.csv`|每个目标窗口的矩阵分支 m、转置 u、分叉 b、入口贡献、版本、别名及矩阵输出的后续累加|
|`edges.csv`|逐条边给出生产者、输出位置、目标槽、各来源回调序号、前后元信息及延后贡献数|
|`guards.csv`|只用矩阵分支入口当时可知的结构和元信息预测，再与观察标签比对|
|`debug.csv`|若窗口数或匹配异常，列出矩阵附近的节点序列。正常时为空|

实机按六个连续节点给观察标签，顺序为 MatmulBackward0、TBackward0、AccumulateGrad、TransposeBackward0、MulBackward0、AccumulateGrad。每卡每步预期 56 组，两个独立启动共 1,120 组。窗口数异常会在导出调试表后报错。名称仅用于标签。未据此认定流上实际发射次数，真实设备任务需单独匹配 profiler。

结构筛选在 m 的 pre 时刻回放。m 有两条非空输出边，其中一路经单边节点到叶。候选 u 的唯一上游已记录 post，u 尚未执行，其后继有两条非空边且恰有一个叶。上游与 m 同 GraphTask、同线程、同设备，两者当前可见的梯度存储不同。多候选取最大 `sequence_nr`，并列时放弃。规则没有引用名称、层号或固定宽度。它仅预测分支位置，不能直接作为并行执行许可。即使命中，仍需事后检查 `linked`、`entry_view`、`view_alias`、`fork_from_view`、`echoes`、`branch_matrix_overlap` 及保存张量风险。

## 多来源和最后一次合并的边界

先在 `edges.csv` 按 run、rank、step、window、dst、slot 分组。同一目标槽的统计在每条来源边上重复，只取一次。不同槽分别核对，不可按源节点去重，同一个节点的两项输出也可指向同一槽。

1. 对 `role=entry`，比较 `incoming`、`observed`、`defined`。它们分别计图边、已执行来源边和有非空梯度的边。有未执行来源、空梯度或未观测输入槽时，先标为需要引擎确认。完全缺失的来源不会生成边行，须结合原始图和 `windows.entry_count` 检查。
2. 对已覆盖的槽，`defined - before_m` 是在 m 的 pre 时还没记录 post 的非空贡献数。大于零即可否定整槽在该时刻已具备全部已观察输入。按 `sources` 中的输出位置和回调序号核实。以每槽 `last_post` 的最大值作为所有已观测贡献均已出现的最早可见界限。与 `m_pre`、`u_pre` 比较时只计回调顺序，不换算成毫秒。
3. 即便每槽 `last_post < m_pre`，也只能保留候选。最后一个来源的 post 与 u 的 pre 之间仍可能有其他钩子、等待、类型或布局调整、异步累加。多来源时 `early_single` 为零，当前筛选主动放弃。与第一项同存储可能发生原地累加，换存储也可能是新分配。版本号、指针和执行序均不足以确定最后写流或完成时刻。
4. 区分入口 u 的贡献与矩阵分支 m 的下游合并。`matrix_late` 是同一目标槽内比 m 的 post 更晚出现的非空贡献数，`matrix_after_u` 只数在 u 的 pre 后出现的贡献。它们表明延后汇入，不能当作 u 尚未就绪的证据。若多路矩阵输出无法唯一归类，窗口字段为 −1，应回查逐边表。
5. 若继续定位，需在引擎处理对应输入槽时对照每次 `InputBuffer::add` 前后、依赖计数归零、入队及实际取出。最小记录包括 GraphTask、目标槽、来源输出位置、剩余依赖数、存储与版本、生产流、消费流及等待事件。需确认最后一次实际写入所处流上的顺序、保存值解包和重算依赖、分配器生命周期、原有梯度钩子与归并顺序，再判断能否改变调度。当前观察没有覆盖这些安全条件。
