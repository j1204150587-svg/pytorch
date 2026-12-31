# 单个原生反向节点的 CPU 验证

在本机 Python 3.12.15、PyTorch 2.10.0+cpu eager 实测。[trial.py](trial.py) 的 12 个用例及 [results.json](results.json) 独立复算通过。包括两个隔离子进程内的反例。没有改训练文件、设备提交或已安装的 torch。CPU 结果不能确认 NPU 工作线程、事件与存储生命周期，也不能作为训练收益。

**节点预钩子与后钩子能覆盖本例的两次乘法及广播梯度归约。直接把 TorchDispatchMode 上下文拆在两个钩子中有异常泄漏风险。** 本例只有一个 `checkpoint(..., use_reentrant=False)`。非连续输入乘可广播的参数，显式传入非连续输出梯度，两个叶张量的梯度都预先置一。热路径让后面的平方先触发重算，冷路径由乘法节点自己触发。每个成功用例逐元素核对节点输入的输出梯度、返回的两份输入梯度和最终两份累积梯度，全部一致。覆盖 FP32、BF16。

|用例|观测结果|
|---|---|
|control、context、tls、tls_bf16|原生 MulBackward0 内有两次 aten::mul。其外层 evaluate_function 中有 aten::sum 和 aten::view，均先于后钩子。两个叶梯度的 aten::add_ 在模式退出后发生。|
|tls_one|跟踪该节点，但仅在第一项满足读取条件的调用内开启独立上下文。离开该调用时上下文已复原，后续 mul、sum、view 仍经过原模式，后钩子再将模式出栈。|
|cold_write|重算在首个 unpack 内触发，观察到 clone 和写入临时副本的 add_。冷重算在额外的 aten::mul 范围内因收集完成提前退出，未进入该次乘法的模式回调。|
|tls_pre_error、tls_dispatch_error、tls_post_error|分别在后注册的预钩子、首次独立操作、先注册的后钩子抛错。清理用的后钩子均未运行，CPU 引擎返回时模式栈为空。独立上下文已退出，全局标记未变，后续新图正常。|
|cold_unpack_error|仅在负例重算中把保存权重变成可广播的切片，触发原生 CheckpointError。没有执行清理后钩子，私有压栈方式的模式未泄漏到新图。|
|context_dispatch_error|在子进程调用公开 __enter__ 后抛错。引擎返回时线程栈深度为 0，但三个 Python 进程级模式标记仍为真。即使正常成功，模式打开期间新线程也能看到这些全局标记。|
|pop_inside_dispatch|在子进程的 __torch_dispatch__ 中调用 __exit__，实际报 trying to pop from empty mode stack。进入回调时，当前模式已经被暂时摘下。|

## 实现边界

- 观察时只给原生目标节点注册一对钩子。浮点输入依赖由本 CPU 小例子的调用方明确给出。单次上下文依据不可变 schema、无别名输出、当前梯度与已知输入的存储、偏移、尺寸、步幅、类型、版本判断，且不在保存值取回期间执行。没有按算子名、调用编号或固定形状选择。源码中的节点名和 CPU 操作名仅检查测试结果。运行时不能依赖诊断分析器、样例的两份张量或直接复用其纯读假设。
- `tls` 使用 PyTorch 2.10 的私有 `_push_mode/_pop_mode`，没有设置 Python 全局模式标记，公开的 is_in_torch_dispatch_mode 也不会返回真。它与公开上下文的可观察语义有差异。正常退出核对栈顶身份再弹出。外层 finally 始终撤销挂钩，仅在栈顶仍属于自己时尝试清理。绝不能在另一线程强行弹栈，也不能依赖后钩子处理异常。真实跨流逻辑还需在每次调度的本地上下文内处理流恢复、记录与等待失败、未发布结果及异常排空。
- 模式能看见分派出来的原地写，但不能覆盖全部底层写入。CPU profiler 观察到归约内部的 aten::fill_，模式看不到。保存张量的 Python 回调通过独立的 sys.setprofile 观察，模式自身只能看见可分派的调用。开启模式在热路径中还额外出现两次 detach，乘法、归约和视图可见同名嵌套 redispatch。设备侧核数、签名与提交必须独立核实。
- 输出记录中 `state_inside` 为本线程进入预钩子模式后，`state_peer` 为此时新建线程，`state_return` 为引擎返回时且外层清理前。三项 flags 分别为是否处于分派模式、是否处于非框架模式和 Python 模式编译标记。两项故意破坏栈或标记的反例只在短命子进程运行。

从此目录复算，去掉 `--check` 可以重新生成本地结果。

```powershell
python -I -B -X utf8 trial.py --check
```
