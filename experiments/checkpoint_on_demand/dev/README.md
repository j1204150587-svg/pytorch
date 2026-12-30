# 保存整数张量时按需启用分流

[生成器](build_demand.py) 接受已修复前向异常清理的 checkpoint 源码，生成 独立覆盖层 `overlay/checkpoint_demand.py` 和 [相对补丁](demand.patch)。不改模型、训练脚本或算子。两个版本使用相同覆盖层。

| 项目 | 值 |
|---|---|
| 输入 `overlay/checkpoint_hardened.py` | `aa0f882bff285d6ad8e974a787972ff27ce37072816bac2296cb5395ad100c98` |
| 输出 `overlay/checkpoint_demand.py` | `7a8bbf37f0f51064cebdfb4b1006f849817016dc398b539e67b1b97ff4e3f13a` |
| C | `TORCH_NPU_CKPT_DEMAND=0`，保留从 checkpoint 前向入口开始的分流 |
| E | `TORCH_NPU_CKPT_DEMAND=1`，只在原前向第一次保存合格整数张量后进入分流 |

两组均启用 `TORCH_NPU_CKPT_INTEGRAL=1` 与 `TORCH_NPU_CKPT_REUSE_READY=1`。关掉整数分流后，按需开关不会独立生效。

## 原理与限制

`_npu_ckpt_frame` 通过原有守卫后，E 由该帧的 `_int_scope` 持有一个 `ExitStack`。原前向 `_checkpoint_hook.pack_hook` 完成元数据记录后，只有普通、同设备、无梯度、strided、非 inference 的整型或布尔张量才可触发 `_IntDemand.trigger`。再次核对线程、父帧、调度模式、图任务、Python dispatch key、当前流和捕获状态。只创建一个空的 `_IntBranch`，既不登记触发张量，也不推断此前任何 tensor 的生产事件。后续读写和跨流保护沿用原实现。没有模型名、算子名、尺寸或层号判断。

在激活前出现嵌套时，外层放弃本次激活。在激活后出现嵌套时，外层禁止继续分流、汇合并清除就绪记录，模式栈仍由外层退出时恢复。正常退出以及保留异常 traceback 的路径都须恢复父帧和调度模式。使用范围仍限已审计过的单线程、默认流纯前向。跨线程并发写、原始指针、第三方调度模式和用户切换流均超出适用范围。

**触发点可能位于算子内部。** 例如本机 PyTorch 2.10 的 CPU index_select 在内部 resize_ 前保存索引，动态模式会看到后续内部调用并触发既有元数据变更守卫。该帧仍可能有一次激活，实际分流为零。硬件验收要分别检查触发、访问、各类分流、汇合、重用和回退。

## 审计

仅在 `TORCH_NPU_CKPT_SIDE_AUDIT=1` 时记录。零计数在日志中可能省略。

| 键 | 口径 |
|---|---|
| `integer_visits` | 每次进入 `_IntBranch.__torch_dispatch__`，含已禁用分支的透传 |
| `integer_demand_activated` | E 首次成功进入调度模式 |
| `integer_demand_inactive` | E 通过入口守卫，但直到退出都未遇合格张量，含触发前异常退出 |
| `integer_demand_fallback` | E 入口守卫拒绝、触发时拒绝或因嵌套停用的次数。一次外层调用可能包含多个嵌套帧，计数可与激活重叠 |
| `integer_rebind_fallback`、`integer_fallback` | 原调度模式的元数据和其他回退，仍独立记录 |

## 本地复算

先按 [CPU 实验说明](../CPU.md) 运行 prepare.py 生成底版，再从本实验目录执行以下命令。Python 环境需安装 PyTorch 2.10。

```bash
python -B dev/build_demand.py
python -B dev/cpu_demand.py
```

[CPU 原始输出](cpu_result.log) 使用 Python 3.12.15 和 PyTorch 2.10.0+cpu。整个 checkpoint 在内存运行，替换入口设备判断、设备模块和流接口。保留真实 PyTorch dispatcher、非重入 checkpoint、saved tensor hook 和反向计算。对照组和候选组使用同一套 [独立用例](demand_cases.py)。

- 无整数保存时，访问 3 → 0。激活前后的持有异常、嵌套调用与异常、外来模式、Python dispatch 禁用、流变化和捕获状态检查均通过。
- 激活前的整数张量与首次触发的张量均未被追溯登记。随后新来源可以重复使用。第二次读取期间通过别名写入，先汇合后失效。受测输出和输入梯度逐元素相同。
- 逆索引独立用例中，C 在就绪等待重用打开和关闭时均与原 hardened 实现的旧计数和模拟流轨迹一致。C → E 的访问从 13 降到 11，均有 4 次分流、2 次跨流保护和 2 次汇合。打开重用时两者均等待 1 次、复用 1 次。
- `sys.setprofile` 独立统计函数入口，与两组审计值分别相符。以上结果仅验证 CPU 控制逻辑，不能代替 NPU 异步依赖检查和性能测量。

## 双卡独立回归

将 [guard_demand.py](guard_demand.py) 与 [demand_cases.py](demand_cases.py) 一同放在原 runner 的 `dev/` 下。原卡 6、7 双 rank 入口执行 `dev/guard_demand.py`，不接受额外参数。C、E 分别显式导出按需开关。两组都需 `TORCH_NPU_CKPT_SIDE_STREAM=1`、`TORCH_NPU_CKPT_SIDE_BOUND=2`、`TORCH_NPU_CKPT_SIDE_AUDIT=1`，按上述开关开启分流和重用，并通过现有 sitecustomize 加载 `overlay/checkpoint_demand.py`。每组确认 `DEMAND_GUARD_OK rank=<0或1> demand=<0或1>` 两个 rank 的标记，末尾预留 4 秒设备采样。
