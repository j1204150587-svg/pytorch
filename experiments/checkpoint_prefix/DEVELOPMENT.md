# 多结果任务之前的就绪点

[方案](plan.md) · [实机预登记](protocol.md) · [两臂启动变量](variant-scf.sh) · [原始补丁](prefix.patch) · [登记内容](local.sha256) · [Level2 判定](l2/README.md)

## 依据

PRIVATE 的 dp 卡 6 第 4 步第 0 帧，流 47 任务 35288 的结束时间为 1798684327371930961 ns。随后排序的首核 35289 对应关联号 41823、连接号 143415。写入核 35295 的关联号为 41827、连接号为 143451。首次收集结束于 1798684327379195176 ns。场景里读排序结果的算术与第一次收集不依赖独立的临时写入。此前 SCRATCH 版本在写入前才发布来源，不能覆盖在它之前的排序。这里把来源就绪的条件前移，同时让两个工厂和随后首次写入都运行在同一条辅助流。

[前组四次 672 帧的窗口](selection/summary.csv)中，按 28 帧计每卡每步的排序与两次后续读取约 22.196–22.677 ms。只看排序结果 Cast 到前缀和会漏掉约 8.1 ms 的排序。[原始时刻](selection/shorter.csv) · [逐步](selection/steps.csv) · [来源旧观察](selection/leaf.csv) · [旧方案的实际争用](selection/history.csv)。这些数是历史工作量，发到另一流后没有保证它们全部消失。先用相同的整步核并集和真实正反序筛选。

## 实现和回退

- 以 PyTorch 2.10 的 [PRIVATE 实测 overlay](https://github.com/j1204150587-svg/pytorch/blob/d4c81fe8372f84679c67f54035d676f89399d354/experiments/checkpoint_private/overlay/checkpoint_scratch.py) 为底，SHA-256 为 ee8d4c2cbfb9091e30d9a3e8e940ff47385378c8a41216bc9997dca2cbbe8c4d。新 [构建器](build.py) 只修改 torch/utils/checkpoint.py。对照 B 与 F 使用 [同一覆盖文件](overlay/checkpoint_scratch.py)，SHA-256 为 528f068bd3056b880b0f310bc307ca4a93b4a4d935a525354b4780337dadd49e。两个开关均默认关，实机 BF 两臂 PRIVATE 始终关闭，前组在跑的二进制和源文件未改。
- 首个已保存的整数使既有 _IntDemand 启用本帧分派。[_PrefixWindow](prefix.inc) 保留此前纯 ATen 读取的整数、产生的浮点结果及各自存储的身份、地址、容量、类型、偏移、形状、步幅和版本。未观察到的张量不能凭当前版本推定已就绪。在无别名、多输出调用之前记录原流事件，确认有新整数输出后才允许后续独立工厂换流。首次使用前辅助流等待该事件，两次来源都要核对并登记 record_stream，带梯度来源仅作受保护的只读输入。
- 工厂只接收明确的浮点 dtype 及设备，限制普通布局、可验证来源和无副作用条件。写入仅允许一个非 out 的私有目标，并在外层再次排除参与梯度的参数、目标别名及越界视图。通过独立 TensorImpl 持有初始临时存储。主流访问临时存储、来源改写或不透明操作前汇合，发布时登记主流。出错时同步并抛错，不重复执行。BF 上不按模型、调用次序或任务号作调度决策。
- 发现原型在循环创建未使用工厂结果时会持有大量引用。本版将来源、浮点私有项及可选整数私有项各限制为 8 个。来源满时淘汰旧就绪凭据，私有项满时汇合并回退。这是条目上限，无法保证任意张量大小都能分配。工作范围限已审计的纯函数单线程 eager 默认流。CPU 模拟中 str 和 tolist 不一定进入分派，所以排除绕过分派的日志、列表、原始存储与外部读写，不把 CPU 行为推定到 NPU。
- [真实 CPU checkpoint 与流模拟](dev/cpu_final.log)覆盖四臂各 14 个用例，检查输出和梯度、分配到写入顺序、来源冲突、绑定变化、异常清理，以及 2,000 次连续申请时的保留峰值。最初测试漏导入 delta，开发过程中容量和审计代码插入位置出错，已在最后生成并校验的覆盖文件上完整重跑。首个训练审计步的 CPU 检查可能清空浮点来源，[独立路由复现](dev/route.log)可见只触发一次工厂、没有迁移写入。正式核对使用每帧位图，见 [解析器](validate.py) 和 [四个正例九个反例](test_hits.py)。位图与计数只在独立审计使用。

## 复现方法

在当前目录用 Python 3.12 与 CPU PyTorch 2.10，第一条使用上述 PRIVATE 原文件。

```text
python -B build.py ../checkpoint_private/overlay/checkpoint_scratch.py --check
python -B dev/cpu.py
python -B dev/route.py
python -B test_hits.py
python -B l2/test_windows.py
```

历史窗口复算需要原数据。把 selection 目录作为相邻 Qwen3-MoE-Infra67-private、Qwen3-MoE-Infra67-mixed、Qwen3-MoE-Infra67-scratch 和 Qwen3-MoE-Infra67-kunpeng 的同级目录。保留原包、前次解析结果、原始日志及工作负载文件。依次在新副本执行 [prefix_window.py](selection/prefix_window.py)、[dependency.py](selection/dependency.py)、[risk.py](selection/risk.py)，已有全部输出时加 --check。缺失大表时先在仅含三个脚本的新目录重建，再用 [摘要](selection/results.sha256) 对照。脚本和窗口都不代表本次实际换流已成功。
