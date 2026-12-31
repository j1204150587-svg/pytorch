# 将前向分流限制在未发布的整数临时存储内

[预登记与门槛](plan.md) · [补丁](private.patch) · [生成器](build.py) · [实测文件](overlay/checkpoint_scratch.py) · [控制 B](variant-scb.sh) · [候选 P](variant-scp.sh) · [冻结摘要](local.sha256)

## 为什么减少一次跨流交接

在 D+R 的非重入 checkpoint 内，前面一次写入涉及主流产生的浮点对象。若将其调走，需要记录主流最新进度、等待它、记录各个读写对象的使用流，并在原流首次接触结果前汇合。后面一次写入的目标可以从分配开始就属于独立流。只要索引在原流的产生事件早已记录，它可与后续主流工作重叠。新方案只尝试后一种，遇到依赖不明的操作先汇合。

firstnode 的 d2b 卡 6 第 4 步，入队 40744、40745 的连接号为 142745、142753，对应主流 47 的任务 34970、34971，设备起点为 1798682138369343493、1798682138369381592 ns。scratch 的同名对照也有相同任务号，但其连接号是 142738、142746。两批时长不交叉配对。

## 实现与安全条件

1. 在 torch/utils/checkpoint.py 增加独立布尔开关 TORCH_NPU_CKPT_PRIVATE，默认 0。与旧前向策略互斥。D、R 在此次两臂中相同。PyTorch 2.10 的 pack_hook 按需启动分派。只在已审查的默认流、单线程、无外部模式和无绕开分派存储写入的纯前向 eager 范围内使用。
2. _IntBranch.__torch_dispatch__ 留下原有整数来源事件与版本检查。只给非别名、带统一分配参数的普通工厂及已归属私有存储的单目标写入建立调度机会。要求整数或布尔类型、无梯度、无动态形状和数据相关输出、无随机种子依赖。写入时排除 out=、可疑元数据修改及重复存储。原流算术和对原流目标的写入照常执行。优化守卫不检查算子名或输入尺寸。首个私有读取前辅助流按对应来源事件等待。
3. 保留私有分配的独立 TensorImpl 供 record_stream 使用。发布给 autograd 时沿用 _IntDemand.retire，确认是当前分支私有分配及活跃的模式后，退出额外分派并汇合。另保留冲突汇合、异常清理、原有失效和同步回退。不能证明绕开分派的外部裸指针写入、并发换绑或第三方副作用安全。此版本不默认使能。
4. CPU 和双卡用例检查正常、独立与别名读写、例外恢复、额外模式和非默认流。CPU 还检查互斥、存储重绑定和 out=。见[CPU 原始输出](dev/cpu.log)、[用例](dev/cases.py)、[设备入口](dev/guard.py)、[审计逻辑](validate.py)。前向每帧期望三次分流调用，其中分配没有对应计算核，实际移动两个计算核。设备任务数及流变化要由独立采样校验。

## 生成与复核

原件为 [retire 归档版本](https://github.com/j1204150587-svg/pytorch/blob/19b6ea79516744a4473b15995b0a1d89405d4897/experiments/checkpoint_retire/overlay/checkpoint_scratch.py)，SHA-256 为 09040d6d94e3739ffef30763c009db80c18ae10e5340cdb1347623d0e2c28c71。Python 3.12、PyTorch 2.10.0+cpu 环境在当前目录执行下列命令。若只有原件和生成器，去掉 --check，输出目录不得已有同名文件。

```text
python -B build.py ../checkpoint_retire/overlay/checkpoint_scratch.py --check
python -B dev/cpu.py
```

独立覆盖文件 SHA-256 为 ee8d4c2cbfb9091e30d9a3e8e940ff47385378c8a41216bc9997dca2cbbe8c4d。训练使用隔离目录和原始启动器，保持全局安装不变。[初始化](setup.sh)和[守卫、审计与采样](series.sh)需原容器和同版本冻结依赖。保留原运行目录断言以避免在存档上重启。
