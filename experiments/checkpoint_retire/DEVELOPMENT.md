# 交付辅助流私有张量时提前退出分派

**这里记录的是本地 CPU 守卫和历史 S 的时间预算。** 新开关的双卡训练效果须按[预登记](plan.md)另测。本改动缩短 PyTorch 观察前向调用的区间，未加入 SIMD 指令。没有测得相对 x98 的优势。

## 实现

[生成器](build.py)核对修补版 S 原件的 SHA-256，再生成[差异补丁](retire.patch)和覆盖文件。原件是用于 S 实际测量的 epoch/overlay/checkpoint_scratch.py，包含关闭的 EPOCH 选项。实测两臂应加载同一个新文件，保持主机、模型、输入、造数、算子和框架依赖不变。

| 文件 | SHA-256 |
| --- | --- |
| 原件 | a7572a1713b0a4e1a7bc2f9cad78c43952f223c17343ffa083ca6e20f429006e |
| retire.patch | 9ff70fe443c593b4134f9ffc68aeac9f6809d7f645501fbbdde0c5611ae469c8 |
| overlay/checkpoint_scratch.py | 09040d6d94e3739ffef30763c009db80c18ae10e5340cdb1347623d0e2c28c71 |

D 与 R 保持开启，EPOCH、INTEGRAL、DEMAND、REUSE_READY、PROGRESS 显式为 0。B 关闭 SCRATCH 与 RETIRE，仅作守卫和数值参照。S 与 U 都开 SCRATCH。仅 U 设置 `TORCH_NPU_CKPT_RETIRE=1`，默认关闭。与 EPOCH 同时使用或没有 SCRATCH 时拒绝开启。

非重入前向中，原 `_checkpoint_hook.pack_hook` 首次保存合格整数就启用 `_IntDemand`。U 还检查后续保存的张量。如果它正是同一帧持有的辅助流私有整数分配，`_IntDemand.retire` 在交给 autograd 时发布当前分支结果。此后本帧按普通主流路径运行，无需再对余下的前向逐次解析 schema 和检查跨流别名。实现不读取算子名、模型参数、形状常数或调用次数。

1. 再查线程、父帧、嵌套、当前流、编译、捕获、跟踪和图任务。要求 Python dispatch key 生效，分派栈仅有本帧进入的模式。无可发布的私有分配时跳过。
2. 只认普通、同设备、无梯度、非视图的整数或布尔张量。要求 `private` 中保存的 TensorImpl 与实参相同，并检查 StorageImpl、布局、版本和独立持有的 allocation 记录。未知别名、视图及外来模式保留原路径。
3. 先标记停用并关闭本帧的 ExitStack，防止 `record_stream` 再入模式。随即在 finally 调用原 `join`，按原事件等待辅助流，向主流登记每份私有分配。登记或等待失败走原辅助流同步并抛出。正常帧清理仍执行，重复关闭和汇合不产生额外任务。`produced` 和 `fresh` 的持有期仍至帧结束。

## 适用范围和风险

沿用已审核的单主机线程、单设备、默认流、纯前向 eager checkpoint。版本限定为 2.10，依赖 PyTorch 私有的 dispatch 栈接口。未支持并发写、外部流越过当前协议、直接修改 Storage、裸指针、换绑、隐藏别名或破坏分派栈的第三方回调。退出保护覆盖正常关闭后再抛出异常，无法为已损坏的底层模式栈提供恢复保证。

同一帧若稍后还有独立任务，它们会保守留在主流，可能损失原有重叠。CPU 的 late 用例中 S 分流 7 次、汇合 3 次，U 分流 4 次、汇合 2 次，数值仍相同。本模型按[严格同序复算](l2/README.md)要求两臂的设备任务、流和事件位置相同。若模型的工作量或依赖发生变化，停止按相同下发归因。

## 本地复现

在本目录执行。CPU 用例依赖 Python 3.12 和 PyTorch 2.10。构建与历史复算使用标准库，默认从同级 Qwen3-MoE-Infra67-epoch 读原件和历史材料。构建也可传入原件路径，预算可用 `--source` 指定 bs_l2 目录。

```bash
python -B -X utf8 build.py
python -B -X utf8 dev/cpu.py
python -B -X utf8 budget.py
python -B -X utf8 budget.py --check
```

[CPU 日志](dev/cpu.log)来自 Python 3.12.15 和 torch 2.10.0+cpu。[本地入口](dev/cpu.py)仅在内存替换设备判断、流和登记接口，运行真实 checkpoint、dispatcher 与反向计算。B、S、U 各覆盖 13 个基本样例、非默认流、同布局视图、嵌套、交付后抛错及恢复。成功用例对照 eager 的输出和梯度要求逐元素一致。regular 的访问次数 16 → 12，仍分流 4 次、汇合 2 次。模拟事件和登记动作的类型及流顺序相同，共 21 条。另测失效、存储变更、未跟踪的同存储别名、其他模式、线程检查、捕获和三类失败注入。线程检查采用临时替换 owner id。CPU 桩不验证真实设备异步执行。

[双卡入口](dev/guard.py)和[共用用例](dev/cases.py)由原 audit runner 依次以 B、S、U 启动。[外层脚本](guard.sh)沿用设备映射、空闲检查和进程采样。每个 rank 应输出一条 `RETIRE_GUARD_OK rank=0 arm=u` 或对应的 rank 和组名，最后保留 5 秒采样。若 NPU 对 index_select 的 out 扩容不支持，只有 eager 和 checkpoint 均抛出同类、首行相同的异常时才标记 OUT_RESIZE_BACKEND_LIMIT。该标记须在结果中保留。

## 可见主机预算

[复算器](budget.py)逐项验证历史 bs_l2 的包、清单、四份修补版 S Level2 及原帧表散列。[336 帧](budget/frames.csv) · [按运行和卡号汇总](budget/summary.csv)。只对固定导出格式，在主线程以同一 ATen 或 NPU 外层包住的 PythonDispatchMode 为区间，减去区间内唯一同名调用。第 4–6 步每次每卡 84 帧，每帧可见 31 个区间。独立审计每帧记录 37 次访问，二者口径不同。

| 历史 S 的观测范围 | 逐卡逐运行 ms/步 |
| --- | ---: |
| 全部可见分派区间扣除内层 | 108.304–112.790 |
| 第二次 index_select 及随后 6 项扣除内层 | 21.729–22.340 |
| 仅随后 6 项扣除内层 | 14.680–15.241 |
| 第二个设备尾窗的 Free | 0.0294–0.0299 |

第二次收集及后续 6 项合计每步 196 个可见区间。第二次收集仍需要主流等待和存储保护，22.340 ms 仅为宽松的主机范围估计，包含 profiler、事件和其他不能省掉的成本。设备第二次 Gather 最短提前 23.430 ms 完成下发。即便节省前向 CPU 时间，等待也可能转移到反向。不能据此推算端到端收益。
