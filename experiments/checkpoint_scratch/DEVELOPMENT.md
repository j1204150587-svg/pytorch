# Checkpoint 前向临时写入的调度原型

[协议](plan.md) · [补丁](dev/scratch.patch) · [代码生成](prepare.py) · [CPU 复核](dev/cpu.py) · [通用守卫用例](dev/cases.py) · [双卡守卫入口](dev/guard.py) · [输入预算](budget/steps.csv) · [分卡汇总](budget/summary.csv) · [启动散列](scratch.sha256) · [B](variant-scb.sh) · [S](variant-scs.sh)

在 PyTorch 非重入 checkpoint 内，仅当原前向保存了合格整数张量，才开启当前帧的 TorchDispatchMode。使用原生 ATen 实现，按 schema 和存储状态为新建临时缓冲区调度写入。只在经审计的单主流纯函数中研究，默认关闭。

1. 首次有条件地写入原流上新分配的浮点暂存。要求带分配参数的非别名返回、独立存储、未见先前使用、设备和版本匹配，写入仅涉及一个目标且返回其别名。各输入必须无梯度、连续、互不共用存储，至少一个整型输入。调度时记录原流就绪事件，对全部输入登记副流使用。遇到目标的任何访问或只读来源的潜在写入前等待完成。无关的计算留在主流。
2. 允许整型临时分配与私有原地写入提前执行。原流来源均须有当前帧的就绪事件和有效版本。整数算术保留在原流。按存储身份跟踪别名，保留独立的分配登记。需要回到原流时先建立等待。
3. 保留原有帧约束、未知调用归并、版本及换绑守卫和异常清理。纯前向不得有分派外访问、数据指针重绑定、自定义存储别名、并发读写或手动流切换。不能凭公共 schema 保证任意外部库的行为。不要在其他用例默认启用。

## 离线生成

准备 PyTorch 2.10.0 的原始 torch/utils/checkpoint.py，SHA-256 为 b6ac0745d58fc891f0f741b433e4fdd59efb1e9fe991c6b3f2b8fc460f7d5d7a。基于 [a35f83bc](https://github.com/j1204150587-svg/pytorch/commit/a35f83bcec6b14968c3b91268bef734b799efcea) 已归档的生成器和存储登记补丁，使用 Git 和 Python 3.12。以下命令从 experiments/checkpoint_scratch 运行，第一步的参数指向该原始文件。

```bash
python -B ../checkpoint_on_demand/prepare.py "$CHECKPOINT_210"
python -B ../checkpoint_on_demand/safety_storage/build_storage.py
python -B prepare.py ../checkpoint_on_demand/safety_storage/checkpoint_storage.py
python -B dev/cpu.py
```

前两条生成 SHA-256 为 ae1c4adb9ddb9fbab52660d99ff5b58f955d9a8d33043ee1319a0b1970e5bc64 的隔离副本。第三条输出 overlay/checkpoint_scratch.py，SHA-256 为 01e9ff777eea58792da870f71902aaa567e3c27dd42f1fd09697ef9ee2a69e48。CPU 复核用真实 checkpoint 和 autograd，流事件用桩替代，不能代替双卡检查。

## 实验环境

B 与 S 分别设置 TORCH_NPU_CKPT_SCRATCH 为 0 和 1。沿用 v4 的通信输入暂存、重算辅助流和回压。旧 INTEGRAL、REUSE_READY、DEMAND 三个外部开关均为 0。S 内部复用按需分派机制，与旧策略互斥。隔离副本和相同 PTA ELF 通过原实验 runner 加载，不覆盖环境安装。不得把修改流、事件和调度的结果解读为设备提交次数不变时单次下发加速。
