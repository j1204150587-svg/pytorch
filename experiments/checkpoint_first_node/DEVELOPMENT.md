# PyTorch 非重入 checkpoint 首个消费节点调度

[预登记](plan.md) · [关键改动](firstnode.patch) · [源文件](overlay/checkpoint_scratch.py) · [生成器](build.py) · [测试](dev/cases.py)

## 使用范围

本实验基于原有跨流重算回压和只读通信输入暂存的受控实验副本。只支持已经审核过的单主流、无外部写入的纯 eager 函数，不直接安装。保留原非重入 checkpoint 的调用时机、原 autograd 节点、算子、线程、通信、计算量、保存量和分配器登记。外部可变状态、隐藏别名、捕获、重入、外部重绑和并发写入无法仅靠张量版本保证，原型不可默认启用。

[B](variant-scb.sh) 与 [N](variant-scn.sh) 加载同一文件。独立变量为 TORCH_NPU_CKPT_FIRST_NODE，默认关。要求 TORCH_NPU_CKPT_SIDE_STREAM=1 和 TORCH_NPU_CKPT_SIDE_BOUND=2，进度百分比策略关闭。依赖 PyTorch 2.10 私有接口 _current_autograd_node 和 _sequence_nr。只有 B 路径确认启用跨流重算时才尝试新策略。

1. _npu_ckpt_replay 每次进入先消费并清空本线程上一个交接位置，任一原始守卫回退均不会穿透旧事件。原有两帧上限和 ready 等待后再检查上一条交接。图任务标识和来源流均相同才在本次辅助流首核之前增加等待。事件已经由该工作线程的主流提交，不依赖未来工作。
2. _NpuCheckpointTicket.consume 仍会为所有非 CPU 张量登记消费流。第一次读到合格的保存量时只记节点序号。首次从另一序号解包时在主流上记录一次事件。相同序号下多个保存量不重复记录，序号碰撞可能使等待延后或漏掉可选机会。不可见节点、变换流、捕获或交接令牌被后来重算替代时退出。未复用持有图或张量的对象，线程局部仅留最后一个事件、流、图编号与身份令牌。
3. 记录位置是前一个消费者之后、下一个保存量使用前。中间可能插入不解包的其他节点。实际落点以 Level2 的主流次序为准。等待只增加次序约束，旧的 ready、done、跨流存储保护及错误处理不变。已进入重算后发生异常不能再运行一次原函数来回退。

## 本地检查

[原始文件](https://github.com/j1204150587-svg/pytorch/commit/28aff864abaeefbcb1dd43324b288e0941944acb)对应 measured/overlay/checkpoint_progress.py，SHA-256 为 48fe02bd0b3423f91b9669aacf57000aa60e788e51b94d4c94208d1398c452cd。可在副本中以该文件为源，或从本目录所附的覆盖文件反向应用补丁得到原件。生成器验证原件指纹，以下检查只读。

```bash
python -B -X utf8 build.py /path/to/checkpoint_progress.py --check
python -B -X utf8 dev/cpu.py
```

CPU 验证使用 PyTorch 2.10 的实际反向节点、保存量解包和梯度。只在内存中允许 CPU 张量命中，以流、登记与等待桩检验控制流。[本地日志](dev/cpu.log)也覆盖新图、序号不变、流不匹配及捕获。双卡通过原 guard_wait.sh 入口分别启动 [B 和 N](guard.sh)，由[实机用例](dev/guard.py)验证真实张量与流。两种测试都检查输出和输入梯度，不能代替训练 2+3 数值审计。

## 实机清单

[本地清单](local.sha256) · [实际加载的文件](scratch.sha256) · [分析与配置](protocol.sha256) · [审计与采集顺序](series.sh) · [训练比较器](validate.py) · [正反短测](short.sh)。文件名沿用原 guard 和 runner，checkpoint_scratch.py 此次是基于 D+R 的覆盖文件，不含 SCRATCH 版前向分派。受控环境中只在原容器新目录运行，各训练启动前后检查独占。发布的清单和脚本用于核对原实验，机器专用目录、已装依赖、模型权重和公共启动器不随分支分发。
