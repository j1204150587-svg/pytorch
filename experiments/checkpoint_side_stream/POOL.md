# 辅助流按事件回收 checkpoint 存储

这是按需重算的独立实现 M。它与[主流进度限流 D](README.md)互斥。不要叠加两份补丁。D 只依赖公开的流和事件接口来保护存储，M 还使用内部存储计数和 TorchNPU 的 _erase_stream 接口。

## 机制

前向记录输入就绪事件。非重入反向首次请求保存的张量时，在辅助流提交重算，主流依赖重算完成事件。显式输入和重算结果保留 record_stream。当前图保存上次消费的中间存储引用，在下一次重算已提交时记录主流消费进度。辅助流等该进度后，才对符合条件的上次中间存储尝试移除主流使用标记。末帧在 autograd 结束回调中按原保护释放。

守卫检查同一图、工作线程、设备、流、Python 强引用、TensorImpl 及 StorageImpl 引用计数，跳过显式输入和共享存储。TorchNPU 原生实现还要求当前流为分配流。未通过独占检查时保留全部原有保护。仅支持已审查的纯函数、单图串行反向、原生分配器和只读的前向依赖。禁止外部持有原始地址、并行消费、内部创建流或隐藏通信。引用计数无法发现外部裸指针。该实现仍是实验原型，不能据此假定任意训练任务都可安全开启。

## 验证方式

在当前目录执行，沿用 D 的运行环境。基线使用原安装。先在独立目录复制原 PyTorch 2.10 的 checkpoint.py 到 refs 下，生成只供测试进程使用的独立模块。

```bash
mkdir -p refs
cp "$(python3 -c 'import torch.utils.checkpoint as c; print(c.__file__)')" refs/checkpoint.py
python3 -B ckpt_dev/patch_pool.py refs/checkpoint.py overlay/checkpoint_pool.py
python3 -B -m unittest discover -s ckpt_dev -p 'test_*.py' -v
mode=audit
source ./variant-pool.sh
torchrun --standalone --nproc-per-node=2 hardware_test.py
```

[完整补丁](checkpoint_event_pool.patch)与生成器产物一致，LF 源文件的 SHA-256 为 `2a1608a5e955ab7d6231853030d568b4447293e9d1f5b98769ccc8c893aa6813`。正式训练从干净 shell 运行 `mode=steady` 和 `source ./variant-pool.sh`，使 TORCH_NPU_CKPT_SIDE_STREAM 和 TORCH_NPU_CKPT_SIDE_POOL 为 1，TORCH_NPU_CKPT_SIDE_AUDIT 为 0，然后执行原 torchrun 命令。显式设 TORCH_NPU_CKPT_SIDE_STREAM=0 可禁用。切回无覆盖的原环境即可恢复原文件。

## 实测

固定双卡 Qwen3 MoE 3B-A0.6B 规模代理，17 张分片侧表，BF16 ZeRO-1，每卡 batch 1024。独立审计每卡 5 步均重算 140 次，主流进度反向依赖 135 次，尝试移除使用标记 4455 次。另测反向的原生 erase_stream 回调由 5 次/步增加到 896 次/步，分配重试为零。与全关相比，loss、logits 一致，梯度、权重和优化器状态抽样通过。小用例覆盖异常、重复反向和回退。未做长周期收敛验证。

最初补充区组受到造数漂移影响。全关对照的两次诊断在 rank 1 相差 16.89 ms，使 M 看起来少了 8.29 ms 造数，超过当时的波动范围。该组仅作诊断。重新运行独立 A/A、相邻分段 A M M A、四对正式窗口和两轮 Level0。造数保持在窗口内，未作扣减。复核中 rank 0 的造数平均少 1.87 ms，rank 1 多 0.87 ms，两者均在初始与复核 A/A 极差内。

每次预热 10 步，同步计时 50 步。全关和 M 分别为 4142.571、3835.032 ms/步，平均吞吐 494.38、534.02 样本/s。A/A 波动 0.094%，正反序四对吞吐增幅分别 8.259%、7.851%、8.051%、7.916%，中位数 7.983%。两轮 Level0 按各 rank 第 4–6 步累计统计。rank 0 的 Free 为 65.856 → 66.487 ms/步，占比 1.622% → 1.775%。rank 1 为 64.773 → 63.045 ms/步，占比 1.599% → 1.682%。两卡的计算核区间并集各减少约 309 ms，未取得稳定的 Free 降幅。两个方案的端到端收益接近，分别使用同组全关对照，不合并或相加。未达到 10× 目标。
