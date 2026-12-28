# PyTorch 2.10 非重入 checkpoint 的跨流重算与事件限流

用于 Ascend NPU 的实验性通用调度补丁，默认关闭。补丁作用于上游 PyTorch 的 `torch/utils/checkpoint.py`。本目录在 TorchNPU 仓库独立分支中归档，单独切换 TorchNPU 分支不会启用它。

## 工作方式

前向完成时在默认流记录输入就绪事件。非重入 checkpoint 第一次实际请求保存张量时，原 autograd 工作线程在辅助流重算，与主流较早提交的反向计算并行。两流用完成事件连接，输入和返回的张量通过 record_stream 保护存储。第 k 次重算前查询第 k−1 次重算开始前记录的主流事件，必要时等待这一旧事件。在链式反向中，这给约两帧的重算保留并发机会，控制待释放张量数量。它无法保证固定的显存上限。

没有增加 Python 工作线程，没有提前执行 checkpoint 函数。算子和核数量保持，设备流分布及事件数改变。只启用跨流、关闭限流在实测中出现严重显存压力和性能回退，请同时使用两个开关。

## 适用边界

仅对已审查的单设备 eager、纯函数、非重入 checkpoint 使用。依赖标准 NPU 缓存分配器、默认流、同一图的反向由单工作线程顺序执行。显式输入、隐式只读权重和闭包依赖必须在前向结束前已就绪，直到反向完成始终有效且不变。请排除依赖外部可变状态、内部通信、内部自建流及并发反向的区域。通用守卫无法发现所有隐式依赖。

默认关闭，显式设 `TORCH_NPU_CKPT_SIDE_STREAM=0` 也会禁用。非目标设备、非默认流、自定义上下文、可识别的捕获、重复反向、显式输入版本变化等在重算前走原路径。重算已经开始后不重试，异常会在连接两条流后抛出。未覆盖任意图、全部 autograd 用法或长周期收敛。

## 在独立目录复核

从此目录执行。依赖 Python 3.12、PyTorch 2.10.0+cpu（449b1768410104d3ed79d3bcfe4ba1d65c7f22c0），实测 TorchNPU 2.10.0.post6 的 38e483e 定制构建，原五项开关关闭。沿用任务原有 torchrun 环境。以下命令不覆盖已安装的 PyTorch。

```bash
set -e
mkdir -p refs
cp "$(python3 -c 'import torch.utils.checkpoint as c; print(c.__file__)')" refs/checkpoint.py
python3 -B ckpt_dev/patch_bounded.py refs/checkpoint.py overlay/checkpoint_bound.py
python3 -B -m unittest discover -s ckpt_dev -p 'test_*.py' -v
```

生成器先校验原文件 SHA-256 为 `b6ac0745d58fc891f0f741b433e4fdd59efb1e9fe991c6b3f2b8fc460f7d5d7a`。已存在的输出不会被覆盖。与 [统一补丁](checkpoint_side_stream.patch) 生成结果相同，LF 源文件 SHA-256 应为 `610cec2bcb9c7d674e21db15923fff722180671c73a3d0feea9893a2479e26f9`。

在干净子 shell 的当前目录里用 `mode=audit` 后 `source ./variant-bound.sh`，利用随附的 [sitecustomize.py](overlay/sitecustomize.py) 在含 LOCAL_RANK 的 worker 中只导入这一份模块。已有 sitecustomize 时需要合并导入逻辑。先在专用空闲设备上用 `torchrun --standalone --nproc-per-node=2 hardware_test.py` 检查真实跨流梯度、回退、重复 backward 和异常。单独执行 `export TORCH_NPU_CKPT_SIDE_STREAM=0` 后同样测试。审计进程结束时核对 NPU_CKPT_SIDE 中的 ready、replay、joined、bound_mark。正式训练重新从干净 shell 执行 `mode=steady` 和 `source ./variant-bound.sh`，沿用原训练命令。基线直接在干净环境运行原命令。

| 变量 | 开启值 | 作用 |
| --- | --- | --- |
| TORCH_NPU_CKPT_SIDE_STREAM | 1 | 启用通过守卫的重算调度 |
| TORCH_NPU_CKPT_SIDE_BOUND | 2 | 在跨流调度内部启用事件限流 |
| TORCH_NPU_CKPT_SIDE_AUDIT | 1 | 仅用于独立计数，正式计时设 0 |

## 双卡验证

固定 Qwen3 MoE 3B-A0.6B 规模代理，17 张分片侧表，每卡 1024，BF16 ZeRO-1，逐层重算。A 使用原 PyTorch，D 使用上述补丁的两项开关。每轮先预热 10 步，首尾同步计时 50 步，保留原始输入构造和 H2D。四对顺序 AD、DA、AD、DA。原始训练入口、DeepSpeed 配置、精度、输入顺序和随机种子保持不变。

| 指标 | A | D |
| --- | ---: | ---: |
| 正式平均步时 | 4141.072 ms | 3835.574 ms |
| 平均样本吞吐 | 494.56/s | 533.95/s |
| rank 0 Free 毫秒/步 | 73.201 | 60.847 |
| rank 0 Free 占比 | 1.804% | 1.626% |
| rank 1 Free 毫秒/步 | 67.287 | 92.110 |
| rank 1 Free 占比 | 1.658% | 2.444% |

四对吞吐增幅分别为 8.112%、8.113%、7.916%、7.719%，中位数 8.014%。全关 A/A 波动 0.282%。两轮独立 Level0 各采第 4–6 步，逐 rank 按总 Free 除以总 Stage。第二轮 rank 1 的第 4 步被归入两段输入等待，Free 绝对值和占比均回退，全部数据保留。每步设备计算时间并集约缩短 303–306 ms，收益主要来自计算重叠。单卡峰值预留显存从 50.885 GiB 增至最多约 58.975 GiB。同步窗口内独立诊断的同阶段造数时间两卡均未变快。5 步审计中两个 rank 的 loss 及 logits 与对照相同，梯度、权重和两组优化器状态抽样通过，零跳步。该数据仅限这个复现模型和测试栈，未达到 10× 吞吐目标。
