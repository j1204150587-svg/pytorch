# PTA 只读通信输入的对齐暂存实验

[正式配对与实测数据](RESULTS.md)使用仓库中的 v4 源码。[可选的 v5 守卫补丁与回归用例](hardened/README.md)进一步限制分配器、格式和分区条件，已独立验证正确性，未复测性能。两版均默认为关闭。

基于 TorchNPU 2.10 的 [38e483ee](https://github.com/j1204150587-svg/pytorch/commit/38e483ee79ec8a3286517808740a811c0f0ae66c)。本分支默认关闭。用同一构建产物做开关对照。原五项 00000，TASK_QUEUE_ENABLE=1，PER_STREAM_QUEUE=0，MULTI_STREAM_MEMORY_REUSE=1，HCCL_OP_EXPANSION_MODE=HOST。

## 改动与限制

[ProcessGroupHCCL.cpp](../../torch_npu/csrc/distributed/ProcessGroupHCCL.cpp) 在张量形式的 AllGather 与 AllToAll 入口调用 stageReadOnlyInput。在原生产流上为非对齐的大块只读视图准备普通临时张量。原 copy_ 完成下发后，沿用 collective 中的事件、跨流登记和 HCCL 提交，临时输入还由 WorkHCCL::lazyDestroy 保留。所有结果仍写入原输出，未更改业务数据类型、元素数、算法或算子实现。

* v4 只在原生缓存分配、默认流、非捕获、非合并、基格式连续 BF16 的同设备张量上验证。v4 仅检查 deleter 等信息，无法可靠排除外部分配和禁用缓存的配置。借用切片至少 512 MiB，源未满足 32 B 对齐，输出 512 B 对齐。梯度记录开启且任一张量需要梯度时回退。未启用动态零拷贝。只测试既定内存复用模式。
* 输入与输出要么独立，要么是 AllGather 的精确本地分区。可用 HBM 至少为 512 MiB。低于输入大小加 1 GiB 时，额外核对分配器同设备、同流的普通非扩展段中是否有至少比输入大 512 B 的闲置整块，跳过图池。快照只是准入提示，实际仍走原分配器，未直接使用缓存地址。并发下快照与分配间的可用量可能变化。分配阶段 OOM 回退。已开始复制或通信后出错不重试。保留额外读的源存储保护和原有输入输出流保护。
* 额外开销是同等大小的设备临时存储、一次普通复制、显存查询以及低空闲量时的分配器快照。异步并发可能叠加多份开销。该实验优先减少暴露在关键路径上的搬移和通知等待，不主张提交次数不变。大块对齐也不能保证在其他设备、拓扑、分片和内存压力下更快。
* 仅限受控实验。未覆盖任意外部指针、跨进程共享、异常注入、长期训练或其他通信算法，不能据此默认开启。

## 双卡回归

按该分支的常规方式构建并安装相同的 PTA 和 op-plugin，先用 npu-smi 和设备文件检查两个空闲设备。示例在已经隔离好两张卡的容器中执行，需 Python ≥3.11、PyTorch 2.10、CANN 9.1.0，显存需能容纳约 6 GB 输出及复制、校验和通信缓冲。两个进程均从本地 rank 选择设备。使用新的输出目录，保证两次使用同一 ELF。可设 EXPECTED_ELF 为编译产物的 SHA-256。

```bash
set -eu
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 HCCL_OP_EXPANSION_MODE=HOST
export TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 MULTI_STREAM_MEMORY_REUSE=1
export TORCH_NPU_HCCL_STAGE_AUDIT=1
for i in 0 1; do
  export TORCH_NPU_HCCL_STAGE_INPUT="$i"
  python3 -B -m torch.distributed.run --standalone --nproc-per-node=2 smoke.py "gm$i" >"gm$i.log" 2>&1
done
python3 -B check.py gm0 gm1
```

[smoke.py](smoke.py) 覆盖独立存储、同存储视图、非默认流、对齐与阈值回退、梯度记录关闭、异步等待及 AllToAll。参考环境启用时两卡共 13 次命中，其中完整尺寸的 7 次在第二张卡。计数不符时先查入口守卫与内存。此处是隔离校验，训练审计与计时另行运行。

[sweep.py](sweep.py) 可按相同方式用目录 window0、window1 分别做关闭和开启的长度检查。执行 `python3 -B sweep_review.py` 对照。这一版会回退早期实验中发现会退化的短消息和已 32 B 对齐的来源。测试脚本仅将内部私有包路径检查改为可选的 EXPECTED_ELF，内容核对方法相同。

正式计时关闭 TORCH_NPU_HCCL_STAGE_AUDIT，分别设 TORCH_NPU_HCCL_STAGE_INPUT=0 或 1，进程启动后不再修改。独立传输时间不能用来换算整步吞吐。
