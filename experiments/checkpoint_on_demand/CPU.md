# 按需启用 checkpoint 整数调度

**固定复现模型实测，主机 CPU 成本独立对照。** 在已经启用前向分流的版本上，按需启用 Python 分派模式使卡 6 和 7 的前向主线程 CPU 时间分别减少 49.81% 和 48.52%。这是一次针对新调度开销的优化。它没有证明相对原生 PyTorch 节省 CPU，也不等价于训练加速或相对 x98 的硬件优势。

## 为什么做

在前一轮全程启用整数分流的实验里，独立 PMU 记录显示，原先已启用重算和通信暂存的前向调用线程约用 102 ms，加入前向整数分流后约用 424 ms。退休指令从 2.62 亿增至 12.51 亿。由于多数操作无关，先减少 Python 分派次数，直接检验是否能缩短鲲鹏 CPU 工作和减少缓存补入。缓存补入和停顿只是计数器指标，并非独占耗时。未引入特定芯片的指令。

[完整补丁](dev/torch210_to_demand.patch) · [仅按需部分](dev/demand.patch) · [控制流和适用范围](dev/README.md) · [独立用例](dev/demand_cases.py) · [恢复异常的底版](dev/torch210_to_hardened.patch)

在 PyTorch torch/utils/checkpoint.py 的非重入路径，_int_scope 持有一个当前帧专属的 ExitStack。前向 _checkpoint_hook.pack_hook 首次保存符合条件的整型或布尔张量时，_IntDemand.trigger 再检查线程、设备、模式和流，从那一刻开始观察后续运算。早期张量没有就绪证据，不能直接被记录成可跨流来源。关闭开关时仍从入口观察。异常时关闭被 traceback 持有的生成器，以及时恢复父帧、调度模式和待汇合的事件。

仅适用于已审核的单设备、单工作线程、默认流、无并发修改的纯函数区域。不能防护绕过 dispatcher 的裸地址修改。某些保存操作可能在算子内部发生，遇存储重绑、元数据变更或其它不受支持的条件会回退。默认关闭，未改安装包。

## 实机与控制变量

使用 [Qwen3_3B_A0.6B 规模代理](https://github.com/j1204150587-svg/Focus/tree/0deeec55e302d9a215723ef8b274ffd346ca4e1f/客户/JD/穿刺/复测/Qwen3-3B-A0.6B)，双 rank，卡 6、7，28 层、32 专家、Top-5、17 张分片表、每卡 1,024，seed 1234。PyTorch 2.10.0+cpu、TorchNPU 2.10 v4、CANN 9.1.0、DeepSpeed 0.19.3、BF16 ZeRO-1，原五项 00000。训练入口、输入、通信、计算、数值与 CPU 亲和性保持。以下两项公用 [PTA 暂存](https://github.com/j1204150587-svg/pytorch/commit/ea785351a5f43f4da91b9eb6425f4e2a56089ed2)、跨流重算与回压、整数分流和就绪等待复用。[C](variant-dmc.sh) 与 [E](variant-dme.sh) 仅切换 TORCH_NPU_CKPT_DEMAND 从 0 到 1。

[计数器实现](probe/self.c) · [窗口](probe/measure.py) · [逐卡逐步](validation_first/cpu_detail.csv) · [两序](validation_first/cpu_pairs.csv)

独立 C E、E C，每腿预热 2 步，取后 3 步。每组每卡有 6 个有效步。无 profiler，不开启审计。用 Python 3.12 sys.monitoring 取原 train.py 第 251 行首次进入到第 258 行首次进入的跨度，即从调用模型到反向作用域前，包括 loss。线程 CPU 用 CLOCK_THREAD_CPUTIME_ID，PMU 通过同一 Linux perf_event_open 事件组只看当前线程用户态，包含探针自身成本。首次观测脚本在上下文退出时重复触发末端行，计数断言失败。改为仅识别有序的 251、258、263 首次进入后，全部四腿按原顺序重跑。下表每行按六步算术均值计算。

| 卡 | C CPU ms/步 | E CPU ms/步 | CPU 降幅 | C 退休指令百万/步 | E 退休指令百万/步 | 指令降幅 | L1I 补入降幅 | L1D 补入降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|6|416.973|209.292|49.81%|1239.078|543.166|56.16%|48.50%|50.55%|
|7|412.482|212.329|48.52%|1241.928|542.336|56.33%|47.72%|50.37%|

卡 6、7 两个方向分别减少 49.58% / 50.04%、48.96% / 48.09%。前端停顿周期总数减少约 50%，但停顿周期占比仍在 56% 左右，每周期完成的指令数也下降。可确认的机制是少做工作。没有证据说明每条指令、单次 ACL 提交或单次 kernel 变快。

## 守卫与设备

- [2+3 命中](validation_first/ov_hits.csv)和[访问次数](validation_first/ov_visits.csv)显示每卡 140 帧共减少 12,460 次 Python dispatch 访问，17,640→5,180，下降 70.635%。两边仍各有 560 次整数调度，输入保护和汇合各 280 次，真实等待和复用各 140 次。未观察到意外回退。
- [双卡数值](validation_first/ov_numeric.csv)中 C→E 的 loss、完整 logits、抽样权重和两套优化器状态差均为零，抽样梯度最大相对 L2 为 7.27×10⁻¹⁰。侧表权重的完整更新哈希存在差异，全关自比也存在这种现象。未证明逐位一致。没有跳步，未注入 overflow。独立用例另覆盖持有异常、私有视图、在途读取后别名写、嵌套与非默认流。
- [三步 Level2 序列](validation_first/ov_l2_checks.csv)与[设备计数](validation_first/ov_l2_submitted.csv)显示 C 和 E 每卡每步均分流 84 个计算核，逐流计算核顺序、非事件队列、指定 ACL 调用、通信签名一致。第 4–6 步每卡 EVENT_WAIT 均为 377，EVENT_RECORD 从 3939 降为 3855。每步减少 28 个记录事件，不能归为设备提交总量不变的纯单次下发优化。B 卡 6 的初次 profiler 导出中断，原始采样在同容器副本中重新导出，训练未重跑。C 和 E 原始导出正常。
- [计算核并集](validation_first/ov_l2_steps.csv)卡 6 从 3432.423 到 3431.072 ms/步，卡 7 从 3438.689 到 3441.155 ms/步。设备时间变化方向不一致。端到端另按 10+50、正反序、造数和 Level0 验证要求独立判定。

## 重建实测文件

从本目录运行。需要 Git、Python、指定的原生 PyTorch 2.10.0+cpu 源文件和独立的 NPU 测试环境。脚本先核对原始源文件 SHA-256 为 b6ac0745d58fc891f0f741b433e4fdd59efb1e9fe991c6b3f2b8fc460f7d5d7a。在临时目录应用补丁，输出到本目录 overlay/，不改 site-packages 或原工作树。

```bash
python3 -B prepare.py /path/to/torch/utils/checkpoint.py
python3 -B dev/cpu_demand.py
```

目标 SHA-256 为 7a8bbf37f0f51064cebdfb4b1006f849817016dc398b539e67b1b97ff4e3f13a。CPU 用例的 stream 采用桩，仅检验控制逻辑。双卡独立用例为 [guard_demand.py](dev/guard_demand.py)，依赖原受控启动器、映射与审计。变体启动脚本依赖原 runner 的 mode、addr_pkg、环境初始化和完整模型；不是独立训练脚本。权重、训练日志、ELF、凭据与大体积 trace 不随源码分发。
