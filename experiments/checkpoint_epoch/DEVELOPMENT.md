# 分配保护和跨流就绪事件

[独立守卫改动](safe.patch) · [就绪事件改动](epoch.patch) · [源码生成器](build.py) · [CPU 模拟](dev/cpu.py) · [双卡入口](dev/guard.py) · [共用守卫](dev/cases.py) · [事件试验](plan.md) · [修补版调度试验](safety_plan.md)

仅修改 PyTorch 非重入 checkpoint。使用 [dba01081 的 SCRATCH](https://github.com/j1204150587-svg/pytorch/blob/dba01081410ea65fedfcd6f0ddd4df10ec203d26/experiments/checkpoint_scratch/DEVELOPMENT.md) 生成 overlay/checkpoint_scratch.py。将原件作为参数交给本目录的生成器，使用隔离副本，保留原证据。下列命令在 experiments/checkpoint_epoch 下执行，需原版 PyTorch 2.10 源文件及 Python 3.12 和对应 torch。

```bash
python -B build.py ../checkpoint_scratch/overlay/checkpoint_scratch.py
python -B dev/cpu.py
```

CPU 负例查找同级 Qwen3-MoE-Infra67-scratch/overlay/checkpoint_scratch.py。只有本地原始目录名正确时才附带旧版错误复现。缺少旧版时打印 LEGACY_SOURCE_ABSENT，仍会运行新版本用例。CPU 用真实 checkpoint、dispatcher 和 autograd，双流和设备事件用桩。实机入口还会检查原设备、开关、覆盖与非默认流回退。

| 版本 | checkpoint 文件 SHA-256 |
|---|---|
| 原始 SCRATCH | 01e9ff777eea58792da870f71902aaa567e3c27dd42f1fd09697ef9ee2a69e48 |
| 只增加保护 | 4eb1869f541615ecbc5a374741b4bca388b66e19cc46bf3350771f6414fba213 |
| 含 EPOCH 独立开关，全部对照共用 | a7572a1713b0a4e1a7bc2f9cad78c43952f223c17343ffa083ca6e20f429006e |

独立加载仍使用 [v4 PTA](https://github.com/j1204150587-svg/pytorch/blob/6d8997b10cd091a9d7b1e16c5ac60b170aec152b/experiments/hccl_input_staging/RESULTS.md)。[A 全关](variant-sca.sh) · [B 已验证组合](variant-scb.sh) · [S 在 B 上仅开 SCRATCH](variant-scs.sh) · [T 在 S 上仅开 EPOCH](variant-sct.sh) · [上卡文件指纹](scratch.sha256) · [验证脚本指纹](protocol.sha256)。独立选项 TORCH_NPU_CKPT_EPOCH 默认 0，设为 1 时需要 TORCH_NPU_CKPT_SCRATCH=1。旧的整数分流、事件复用和按需激活外部选项须关闭。

## 保护范围

1. 返回值与 self 可能指向同一对象。扩容还可能保留 StorageImpl 但变更分配地址。首次写入前排除 out=、非首个 self 和不唯一的写别名，确认原始版本、地址、容量和布局。异常或写后身份改变时先停用并同步，登记主流再归并。含梯度的输入、被观察过的目标、视图和布局不符均不适用。
2. 每个帧只有一对流。原流新得到的整数结果只记录该时刻的本地序号和原版本。辅助流已等待主流时序号才递增，后续首次跨流读取时，较早的版本已被该次等待覆盖。仍在同一序号的结果需要新的就绪事件。写入失效、首次冲突汇合、分配器跨流保护和退出清理照常执行。
3. 仅研究经审计、无外部副作用的单主流函数。版本计数无法覆盖任意外部分配换绑、裸指针、绕开分派的写入或手动并发访问。原型默认关闭，不在未知代码上自动启用。
