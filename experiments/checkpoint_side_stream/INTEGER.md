# PyTorch 2.10 非重入 checkpoint 的前向整型分支调度

**实验归档，默认关闭。** 适用于经审查的单设备、单主流、无隐含副作用的 eager checkpoint。调度入口在 PyTorch 的 torch/utils/checkpoint.py。本仓为 TorchNPU 仓库，切换仓库分支本身不会改变系统安装。

## 机制

在非重入 checkpoint 的原始前向期间，用 TorchDispatchMode 观察整型临时张量的来源、别名和写目标。只把满足守卫、无梯度的独立临时分支交给同设备辅助流。缓存区在生产流分配，记录输入就绪事件，首次主流使用或离开区域前等待并用 record_stream 做双向存储保护。主机仍逐次执行原始调用。内核、公式、精度、计算序列和业务通信保持，流和事件数量发生变化。代码不依赖模型层数、核名、特定形状或调用序号。只在测试断言和离线 trace 中按核名核对命中。

在固定复现模型的两卡 Level2 第 4–6 步里，每个 rank 将 252 个前向核移到辅助流。每步 28 次私有索引写与主流已有工作相交，每步计算并集缩短约 34–38 ms。主机前向作用域反而增加约 300 ms，当前负载能覆盖大部分开销。端到端结果不能外推到下发受限的模型。

## 使用限制

- 只用于明确评估过的纯 eager 区域和标准 NPU 缓存分配器。要求普通 strided 张量，所有读写均经 dispatcher 可见，无外部指针读写、可变闭包、并发修改、内部流切换、通信、跨线程反向或异步自定义副作用。不要嵌套其他模式。涉及重算时同时遵循本目录原 README 的要求。
- 默认流、捕获、上下文、输入、梯度和存储均有保守检查。可识别的外部写、混合输入和未知依赖留在主流。动态守卫无法证明任意算子和闭包安全。已开始的计算异常直接传播，不重放。未验证任意动态图、图捕获、任意多流、长周期收敛或与其他实验的兼容性。
- 两轮各四对均看到组合相对仅回压重算的正向计时。首轮增量中位数约 1.00%，复核为 0.93%，复核有一张卡的输入生成时间变化超过全关噪声。独立开关两轮都未通过造数归因检查。保留实验用于复核，不能将这组数字视作已复现的独立收益。未默认启用，未合入发布包。

## 生成与自测

在本目录运行。实测 Python 3.12，torch 2.10.0+cpu，PyTorch 提交 449b1768410104d3ed79d3bcfe4ba1d65c7f22c0，torch_npu 2.10.0.post6 定制构建，CANN 9.1.0。生成脚本先核对原文件、前置补丁指纹。独立补丁 checkpoint_integer.patch 已经包含前置回压代码，不要再叠加 checkpoint_side_stream.patch。下列环境变量在新建的独立 shell 内使用，沿用训练容器、双 rank 可见设备以及既有依赖。

```bash
set -e
mkdir -p refs
cp "$(python3 -c 'import torch.utils.checkpoint as c; print(c.__file__)')" refs/checkpoint.py
python3 -B ckpt_dev/patch_integer.py refs/checkpoint.py overlay/checkpoint_integer.py
echo 'a6d62aeb031c69306b8b7b05ee8e40969c2a2d253f7e90069fd43e133dd3b1ed  overlay/checkpoint_integer.py' | sha256sum -c -
mode=audit
source variant-integral.sh
for flag in 0 1; do
    TORCH_NPU_CKPT_INTEGRAL=$flag python3 -B -m torch.distributed.run --standalone --nproc-per-node=2 hardware_integer.py
done
```

对原训练命令，在新的 shell 中先 `mode=steady`，再 `source variant-integral.sh` 以单独检验前向分支，或 `source variant-combined.sh` 以同时检验回压重算。入口为 Q67_CKPT_FILE 和随目录的 overlay/sitecustomize.py，仅 torchrun 工作进程导入。使用自有 sitecustomize 的环境须先核对导入链。正式计时关闭审计。显式 `TORCH_NPU_CKPT_INTEGRAL=0` 关闭前向分支。彻底回退时退出该 shell，使用未注入任何开关和导入路径的原始命令。
