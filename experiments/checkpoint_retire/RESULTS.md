# 保存私有临时张量后退出 PyTorch 分派

**固定 Qwen3_3B_A0.6B 规模复现模型实测。鲲鹏主线程前向退休指令减少 9.40%–9.52%，没有通过端到端筛选。** 正序吞吐增加 0.2751%，反序增加 0.1833%，预登记要求两个方向分别超过 0.2%。不重复抽样，不并入交付组合。

[预登记](plan.md) · [代码提交](https://github.com/j1204150587-svg/pytorch/commit/130ea5294a7a987da79cd4c44cb92103691c4ad1) · [改动与保护](DEVELOPMENT.md) · [逐流与调用归因](DISPATCH.md) · [局部路径](path_stats/README.md) · [Arm 严格复算](postcheck/strict_arm.log)

## 实验边界

2026-12-31，逻辑卡 6 和 7，双 rank、各 1,024，17 张分片表，28 层、32 专家、Top-5，BF16 ZeRO-1，seed 1234。PyTorch 2.10.0+cpu、TorchNPU 2.10.0.post6+git38e483e.hstu5.default1 的 v4 副本、CANN 9.1.0、DeepSpeed 0.19.3。训练脚本、模型、造数、算子、通信、CPU 亲和和设备配置固定。原五项 00000，进度等待、EPOCH 等均关。[运行文件摘要](scratch.sha256) · [校验文件摘要](protocol.sha256)。

- [B](variant-scb.sh) 开启 checkpoint 跨流重算与回压上限 2、只读通信输入暂存。作为守卫及数值参照。
- [S](variant-scs.sh) 在 B 上打开安全修补版 SCRATCH。[S 的旧正式结果](https://github.com/j1204150587-svg/pytorch/blob/998aa82584ee8f6ecc86a9b5d5c95fa21044372f/experiments/checkpoint_epoch/RESULTS.md) 未通过造数归因，本次只以 S 为独立对照。
- [U](variant-scu.sh) 仅另开 TORCH_NPU_CKPT_RETIRE。PyTorch 非重入 checkpoint 的 _checkpoint_hook.pack_hook 确认辅助流私有整数临时量交给 Autograd 后，_IntDemand.retire 沿原事件及存储保护发布结果，结束本帧的分派模式。单流纯函数、无外部写入等适用范围见[保护说明](DEVELOPMENT.md)。默认关闭。

## 激活和正确性

CPU 守卫和双卡 B、S、U 守卫通过。实机没有触发 out 扩容受限标记。[独立 B S U S 审计](hits.csv)每次预热 2 步测 3 步，命中含预热。S、U 每卡 140 帧，560 次分流和 280 次归并，U 退出 140 次。访问由 5180 降至 4200。首步有额外路由审计。独立 Level2 无此审计，每步每卡前向可见模式数从 868 降到 672，少 196 次。

[12 组数值比较](numeric.csv)的 loss、logits、权重更新样本和稠密优化器状态样本差为零，梯度和侧表优化器样本最大相对 L2 分别为 4.0654×10⁻⁹ 和 3.5318×10⁻⁹。侧表完整更新哈希在 S 自比也不同，无法保证全量逐位相同。均无跳步，未注入溢出或验证异常恢复。

## CPU 和设备时间

[PMU 配对](scpmu/cpu_pairs.csv) · [逐步样本](scpmu/cpu_detail.csv) · [Level2 核验](l2/replay/summary.json) · [逐卡逐步](l2/replay/steps.csv)。PMU 单独预热 2 步测 3 步，运行率均为 100%。前向含 loss，只测训练调用线程，用户态指令由 perf_event_open 计数。前向加反向列为主机墙钟范围的 S 减 U。Level2 的分派区间并集和计算核并集分别在另一组 4–6 步上取 S 减 U。时间均为 ms/步，各列不能相加。

| 顺序 | 卡 | 前向线程 CPU，S → U | 指令降幅 | 前向加反向缩短 | 分派区间缩短 | 计算核并集缩短 |
|---|---:|---:|---:|---:|---:|---:|
|SU|6|224.274 → 205.058|9.519%|5.732|26.858|3.376|
|SU|7|224.698 → 204.956|9.500%|−1.680|19.609|0.327|
|US|6|226.478 → 205.672|9.400%|0.861|26.362|0.970|
|US|7|217.442 → 207.094|9.468%|1.457|24.776|3.155|

L1 指令与数据缓存补入次数分别减少 3.07%–11.99% 和 5.97%–8.50%，每千条指令的补入量未稳定下降。前向节省的大部分时间在反向主机窗口重新出现。没有加入 SIMD，也没有证明单次 ACL 发射加快或相对 x98 领先。672 帧物理提交及流一致。第二次收集即使排队超过 33 ms 也仍提前下发，见[完整分解](DISPATCH.md)。

## 无 profiler 筛选

[原始两对](short_retire.csv) · [筛选记录](rescreen/attempts.csv) · [进程窗口](rescreen/windows.csv) · [入选组](rescreen/selected.csv)。各臂独立预热 4 步，原窗口首尾同步测量 10 步，含造数。步时为最慢卡秒数乘 100，吞吐为 20,480 除以该秒数。八个进程窗口内缩 5 秒后各有 6 个有效采样，主缺页和读盘增量均为零，没有 D 状态，无剔除和重测。

| 顺序 | S ms/步 | U ms/步 | S 样本/s | U 样本/s | 吞吐变化 |
|---|---:|---:|---:|---:|---:|
|SU|3788.191|3777.797|540.627|542.115|+0.2751%|
|US|3778.895|3771.980|541.957|542.951|+0.1833%|

未通过短测门槛。未启动该项的正式 10+50、独立分段和 Level0，没有可入账的训练或 Free 收益。保留[历史组合直比](https://github.com/j1204150587-svg/pytorch/blob/6d8997b10cd091a9d7b1e16c5ac60b170aec152b/experiments/hccl_input_staging/RESULTS.md)，不拼接历史数据。

## 复核

19 次运行、8 个逐卡 Level2 采样、9 张表及 24 件 Level2 输入均核对。[原始包清单](archives.sha256)外部 SHA-256 为 16b84a9e6f1e9631c47ff9d856a7a97d08b563041a74cb859c08c41bf90ac05a。原始大包与覆盖文件随实机证据保留在工作区。运行器依赖现场目录，不能在未准备环境的机器直接启动。

x86 NumPy 2.3.5 与 Arm NumPy 2.2.6 对卡 7 的三个侧表二阶矩相对 L2 计算末位相差一个双精度表示间隔，严格字节比较在 x86 停止。原容器用同一[复核程序](replay_retire.py)逐字节通过，未放宽门槛。另用[独立程序](decimal_check.py)核对 384 个数组，对 9 个非零差以 100 位十进制复算，[数值明细](decimal_check.csv)保留全部结果。未更改实机原数。
