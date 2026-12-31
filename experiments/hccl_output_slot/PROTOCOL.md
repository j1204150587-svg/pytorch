# 单块缓冲区上的双卡 AllGather 传输诊断

只在既有卡 6、7 的独立传输 runner 中使用，单机两进程，每进程仅操作一张逻辑卡。[传输入口](probe/slot.py) · [固定设计](probe/protocol.py) · [结构和判据](probe/review.py)

该脚本不加载训练脚本、模型、DeepSpeed、checkpoint 或优化补丁，不改通信算法和算子。通过与否仅供决定是否值得开发 PTA 原型，不能认定为训练或单次下发提速。

## 已有依据与待测问题

[历史地址](https://github.com/j1204150587-svg/pytorch/blob/6d8997b10cd091a9d7b1e16c5ac60b170aec152b/experiments/hccl_input_staging/RESULTS.md)显示，调用者的输入恰为输出中本 rank 的槽。标准原地访问已在[原库隔离测试](https://github.com/j1204150587-svg/pytorch/blob/6d8997b10cd091a9d7b1e16c5ac60b170aec152b/experiments/hccl_input_staging/RESULTS.md)和训练使用。这里不允许任意部分重叠。旧 [J](https://github.com/j1204150587-svg/pytorch/blob/4c5b1814b4963bb4aec22201a3b77ddd6ad9a255/experiments/hccl_output_staging/RESULTS.md) 在一端加临时输出，只搬回远端片。双端方案在另一端合计还需同时分配三个分片，曾因[大块不足](https://github.com/j1204150587-svg/pytorch/blob/6d8997b10cd091a9d7b1e16c5ac60b170aec152b/experiments/hccl_input_staging/RESULTS.md)未进入训练。

这次新问题是能否直接把原有 R 输入写入临时输出的本地槽，减少一个分片的临时空间，并保留传输收益。固定偏移 **112 B**。旧[独立扫描](https://github.com/j1204150587-svg/pytorch/blob/4c5b1814b4963bb4aec22201a3b77ddd6ad9a255/experiments/hccl_output_staging/RESULTS.md)的 112、240、368、496 B 同余选择曾给出近似时延。取最小值。分片长度 B 对 128 取余 80，故 (112+B) 对 128 取余 64，合槽后的输入仍对齐 64 B。历史双端 64 B 输出偏移在合槽时仅对齐 16 B。原始扫描只测了分开暂存，不能预言新的原地传输结果。**本轮不扫描偏移。**

## 固定工作量

每次通信都调用一次原始同步 `dist.all_gather_into_tensor`。BF16 每端发送 B 字节，接收区 2B 字节。本地原分片不在回搬时改写，远端结果最终回到原对象。输入与输出是一维连续张量，原始输入必须严格等于本地槽。仅允许发送独立存储或接收缓冲区本地槽，检查 StorageImpl、地址、总长和偏移。每次调用起点和终点都保留所有权。

| 臂 | rank 0 额外复制 | rank 1 额外复制 | rank 0 / 1 临时申请字节 |
|---|---|---|---|
| R | 无 | 原始输入到独立输入 B | 0 / B |
| P | 仅回搬远端 B | 原始输入到独立输入 B，回搬远端 B | 2B+112 / 3B+112 |
| U | 仅回搬远端 B | 原始输入到临时输出本地槽 B，回搬远端 B | 2B+112 / 2B+112 |
| F0 | 同 U | 同 R | 2B+112 / B |
| F1 | 同 R | 同 U | 0 / 2B+112 |

F0、F1 模拟仅一端具备资源时另一端回到 R。R 在原库中通过标准 `copy_` 复现原输入暂存的传输行为。U 对 P 只改变一端输入暂存的分配和地址别名，U 对 R 评估增加暂存输出后的总成本。额外复制按有效载荷计，读和写各 B 字节。表内申请未计分配器取整。主长度 B=3,009,491,280 时，P 与 U 该端分别申请 9,028,473,952 与 6,018,982,672 字节。

## 启动及复算

沿用原宿主机 `micro_wait.sh`、`micro_launch.sh`、`micro_run.sh` 的独立副本与 `affinity.sh`，保留设备预检、fuser、映射、两卡锁、原容器、亲和和 npu-smi 过程采样。将副本的入口和摘要行从 `alignment.py` 改为 `probe/slot.py`，另核对 `probe/protocol.py`、`probe/review.py` 的散列。若副本命名为 slot，确认 wait → launch → run 均指向对应副本，容器内最后一条仍是

```bash
exec python3 -B -m torch.distributed.run --standalone --nproc-per-node=2 --no-python /bin/bash affinity.sh probe/slot.py "$PWD/$name"
```

只在原守卫预检通过且无 STOP 的独立目录，经宿主机等待脚本启动。以下假设副本使用 slot 名称。不要直接执行容器内命令。运行目录需全新。

```bash
bash slot_wait.sh slot1 2 base inspect >slot1.wait 2>&1
python3 -B probe/review.py slot1 >slot1.review.json
```

只用 2.10.0+cpu、38e483e 的原始五项同库、00000、HCCL HOST、原任务队列、默认内存策略。两进程按原 runner 的 LOCAL_RANK 映射到 npu:0 和 npu:1。脚本核实 ELF、可见设备、亲和、开关、张量和逐次传输。任一失败则停止，保留全部输入、日志及剩余记录。真实分配异常停止该次测试，不以跳过失败样本或自动改臂替代预定回退场景。复核程序检查原始采样与两张卡的工作进程、两份信息文件和两张完整 CSV。结构异常退出非零。有效但不达门槛时保留 JSON 的 false 结果。

## 固定次序和判退

1. 主长度 R P U、U P R、R P U、U P R，每臂每轮预热 2 笔测 5 笔。另测 1 GiB+336 B、2 GiB+80 B 两长度，各 R P U、U P R，每臂预热 1 笔测 3 笔。最后主长度另做 R F0 F1、F1 F0 R，每臂预热 1 笔测 3 笔。每端共 156 行，含 42 行预热，所有行都检查内容。
2. 每笔更换分片标记并污染原远端槽。计时前两端同步、屏障、再次同步。计时含实际申请、原生输入复制、完整 AllGather、所需回搬和末尾设备同步。两端取慢端纳秒值，每区组各臂算中位数，以同组 R 减对应中位数为节时。独立验证阶段逐块检查原始输出、暂存输出、发送区、原始存储和视图元数据，验证过程不计入计时。多个 rank 各自的时长不能累加。
3. 主长度四组 R 中位数极差不超过 3 ms，U 对 R 每组净节约至少 8 ms，另两档长度的两序均节约，全部配对的 rank 1 分配峰值增量中位数 P 减 U 至少为分片的 99%。否则传输不通过。两个回退方向每组相对 R 回退不得超过 3 ms。超限即使两端同时成功很快，也淘汰按本地条件独立启用的方案。不允许为命中增加额外 HCCL 协商、修改模型与优化器或按卡号定制。
4. Python 的额外 `copy_` 在同步 HCCL 调用返回后由调用流提交，显式回搬会让共享视图版本比调用前多 1，脚本逐次对照。外部张量内容、地址和布局必须保持。该脚本没有实现 PTA 内部的版本、生命周期和完成事件语义。若进入原型，需要在 `ProcessGroupHCCL::_allgather_base` 中沿用原 Work 输出、同步关系和分配器保护，在 HCCL 流 post 中于完成事件之前回搬，并要求版本增量与原生一致。合槽的输入和临时输出应按同一块存储保护。不得把 Python 诊断当作可部署功能，未测故障恢复或 OOM 注入。
