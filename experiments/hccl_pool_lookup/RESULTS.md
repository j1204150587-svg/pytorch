# Qwen3 双卡 AllGather 前缓存块查询

**固定复现模型实测，未通过训练收益筛选。** 在鲲鹏 920 上，卡 7 的集合通信调用线程少执行约 71% 的用户态指令，L1 数据缓存补入少约 73%。两个方向的 c10d 入口中位数分别降低 26.22% 和 12.45%，未达到预设的 50%。两序线程 CPU 时间方向不一致。原等待窗口缩短不到 0.1 ms。保留诊断原型，默认关闭，未合并进已有组合。

## 改动与边界

[实测代码 a5550ea9](https://github.com/j1204150587-svg/pytorch/commit/a5550ea9d9008b98ae3a202091a5f6913299c06d) · [对齐实装基底 6afb5a30](https://github.com/j1204150587-svg/pytorch/commit/6afb5a30d31d13f366dacde2ca1b6e12f3effc8d) · [源码差异](native/lookup.patch) · [构建核验](native/audit.json) · [B](variant-ixb.sh) · [L](variant-ixl.sh) · [源文件与启动指纹](index.sha256)

- 复现 Qwen3_3B_A0.6B 规模训练，28 层、32 专家、Top-5、17 分片表。主机逻辑 6、7 双 rank，原进程亲和与设备锁，种子 1234，每卡 1,024 样本，BF16 ZeRO-1、FP32 累积和通信、overlap_comm 关闭。PyTorch 2.10.0+cpu、TorchNPU 2.10.0.post6+git38e483e.hstu5.default1 的独立重编副本、CANN 9.1.0、DeepSpeed 0.19.3。原五项 00000，任务队列 1、按流队列 0、跨流内存复用 1、HCCL HOST。原训练代码、输入顺序和通信算法保持不变。
- 基底原样复现 v4 ELF d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75。新 B、L 实际加载相同的 26238e73cc3e90acbe47695d8e164f6a2c62c277dee0a14e49baacd4c4187440。两臂共用 checkpoint 7a8bbf37f0f51064cebdfb4b1006f849817016dc398b539e67b1b97ff4e3f13a，均开跨流重算、上限 2 和 v4 输入暂存。整数分流、进度、按需启用、事件复用均关。未启用输出暂存。唯一差异是 TORCH_NPU_HCCL_STAGE_LOOKUP 从 0 到 1。
- BF16_Optimizer.update_lp_params 每卡每步经 c10d::_allgather_base_ 进入 ProcessGroupHCCL。卡 7 的 3,009,491,280 B 只读输入需要暂存。stageReadOnlyInput 先查询物理空闲 HBM。低于 512 MiB 或查询失败仍拒绝。若低于输入字节加 1 GiB，B 构造全设备快照并找候选块。L 通过 queryStagingCapacity 在原生 DeviceCachingAllocator::stagingPoolQuery 持有原锁，按流和大小在大块池 lower_bound，保留 512 B 余量，不持有空闲块指针。发生捕获、延期登记、历史采集或无法判断仍回到原查询。实际分配、OOM 处理、输入复制和流保护不变。
- 查树命中只提供准入提示。向上取整、分块限制与并发分配都可能使后续分配不能复用该块。空闲树不反映其他分配器和驱动占用，没有安全依据跳过 aclrtGetMemInfo。沿用原生缓存分配、默认流的 v4 实验边界，未采用后续 v5 加固，未验证禁用缓存、自定义分配器、换绑基址和静默检测。
- [2+3 审计](hits.csv)按 B、L、B 串行。各次两卡每步均重算 28 帧，卡 7 各输入暂存 5 次，L 卡 7 新查询 5/5 命中且与旧快照逐一相同。卡 6 均未触发。审计采用双查并以旧判定执行，单查运行的复制与发射另看 Level2。[数值](numeric.csv)三组两两比较，loss、logits、梯度、更新及稠密与侧表优化器样本差均为零。侧表全量更新哈希存在不同，B 自比也有，未证实逐位一致。均未跳步，未涉及溢出策略或注入溢出。

## 鲲鹏调用线程

[采集代码](pmu/measure.py) · [硬件事件](pmu/self.c) · [内核映射](refs/events.log) · [40 次调用](pmu_results/pmu_calls.csv) · [各腿中位数](pmu_results/pmu_medians.csv) · [配对](pmu_results/pmu_pairs.csv)

独立 B L L B 各预热 2 步、测量 3 步，Python all_gather_into_tensor 原函数从进入到返回的逐次中位数。原始事件由 perf_event_open 跟随调用线程，用户态计数，未外推。CPU 时间含内核态。下表均为卡 7，时间单位 µs。

| 顺序 | 线程 CPU B → L | 墙钟 B → L | 用户态周期降幅 | 退休指令降幅 | L1I 补入降幅 | L1D 补入降幅 |
|---|---:|---:|---:|---:|---:|---:|
| BL |578.49 → 616.42|1063.58 → 1710.02|61.05%|70.81%|6.42%|73.53%|
| LB |704.36 → 456.05|1521.25 → 1195.46|57.83%|70.57%|5.65%|72.99%|

正序 CPU 增加 6.56%，反序下降 35.25%。每组三次调用自愿切换共 498 → 935、826 → 672 次。未测每次内核调用时长，无法将墙钟或线程 CPU 波动直接归因于调度。卡 6 未命中，指令变化在 ±0.14% 内。以上仅为该主机局部工作量，未验证 x98，也未证明来自鲲鹏特有指令。

## 提交与依赖

[入口和分段](l2/replay/producer.csv) · [逐次关联](l2/replay/links.csv) · [全分位数](l2/replay/latency.csv) · [设备锚点](l2/replay/critical.csv) · [两端比较](l2/replay/checks.csv)

独立 Level2 取每次第 4–6 步。卡 7 每步 1 次。单位 µs，三样本按最近秩取 P95、P99，均为最大值。GetMemInfo 后一列指返回到 aten::empty 开始的整个间隔。各项分位数分别计算，不能相加。服务和 Node 列含异步提交期间的等待。

| 运行 | c10d P50 | P95/P99 | GetMemInfo P50 | 查询后至 empty P50 | AG 入队 P50 | 排队 P50 | 消费服务 P50 | Node@launch P50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| db |1651.94|1722.99|1295.88|223.59|0.98|13.37|9790.79|9768.49|
| dl |1218.79|1310.39|1105.29|5.51|0.85|15.40|10050.67|10029.08|
| d2l |1278.74|1953.67|1161.81|5.01|0.95|11.78|8720.13|8698.82|
| d2b |1460.60|1492.02|1135.75|204.78|0.65|40.28|9551.04|9531.49|

卡 7 查询后至分配的准备间隔两序均减少约 97.5%。该段还包含其他工作，不能把全部降幅算作树查询自耗时。反序 L 的最大入口时延升至 1953.67 µs，其中显存查询 1841.83 µs。c10d 返回至少早于前驱 Cast 结束 63.580 ms，通信消费结束至少早于输入就绪 58.942 ms。输入就绪后 0.920–1.179 µs 启动通信。逐步取较慢端再求均值，从 Cast 结束到等待结束仅缩短 0.049 / 0.096 ms，到后续两次写结束缩短 0.051 / 0.081 ms。卡 7 自身等待窗口正序缩短 0.006 ms、反序增加 0.010 ms。无持续设备节时。

[逐步发射](l2/replay/steps.csv) · [提交签名](l2/replay/submitted.csv) · [逐流](l2/replay/physical.csv) · [队列核对](l2/replay/comparison.csv) · [未配对项](l2/replay/unpaired.csv) · [原判与补充复算](l2/replay/summary.json)

- 卡 6 / 7 每三步分别有 37,807 / 37,810 个计算核、33,944 / 33,947 次非事件入队、51,351 / 51,352 项可见物理任务。每步 HostArgs 12,601–12,602 / 12,602–12,603 次，另各 1 次 Handle。每卡每步有 27 次主机等待未见对应硬件任务。两序同卡的 ATen、非事件入队、ACL、集合通信、事件记录与等待、逐流设备任务及已关联的逐步提交可对齐。卡 7 每步仍有一次原输入复制。
- 严格检查未通过。反序 L 的卡 6、7 在第 4 步和两端队列开始前各有一笔 Runtime@EventDestroy，未见配对的外层 API 或入队。补充程序逐笔保留，核实没有关联设备任务，只允许该类窗口前记录继续诊断。其余 2,313 次入队销毁均可配对。正序卡 6 共少 3 次后台销毁，其余总数相同但位置不同。完整队列均不相同，不声称所有 Host 提交相同。

## 无 profiler 短测

按[短窗原数](evidence/short_index.csv)，保持原计时窗口和输入，预热 4 步，首尾同步测量 10 步，吞吐为 20,480 除以慢卡秒数。

| 顺序 | B ms/步 | L ms/步 | B 样本/s | L 样本/s | 吞吐变化 |
|---|---:|---:|---:|---:|---:|
| BL |3836.790|3837.057|533.779|533.742|−0.0069%|
| LB |3827.417|3826.716|535.087|535.185|+0.0183%|

预登记要求卡 7 两序 CPU 和 c10d 中位数均下降至少 50%，指令和缓存补入同向，另有持续 7.6 ms 的设备节时或两序短测都超过 0.2%。未满足。[进程与主机抽样](evidence/interval_health.csv)的四次短窗内各卡有 5–6 个样本，内缩 5 秒后至多 1 次主缺页，最多读盘 0.016 MiB。短窗分辨率有限。未启动全关自比、10+50 正式配对、造数跟踪和 Level0。无新增合格的端到端或 Free 收益。

## 本机证据重放

[双包散列](archives.sha256) · [解包](unpack_verified.py) · [15 次运行重算](replay_index.py) · [严格检查](l2/analyze.py) · [补充重算](l2/diagnose.py)

原始采样和私有运行环境保留在本机。Python 3.12 与 NumPy。首条只对未解包目录执行。Level2 另需同级 Qwen3-MoE-Infra67-residue/l2 的 compare.py、control/audit.py，输入为 preview.tgz 及 refs/traces.sha256。与完整包的 24 项文件均一致。严格检查原样失败返回 1，补充检查完成后返回 2。最后一行在已有完整表的本地目录运行，首次生成请去掉 --check。

```bash
python -B -X utf8 unpack_verified.py . --archives-sha256 f1f4ed35c3527d479ca2ec354b40cc524b59805328780dd8952d5a6f5a73a08d --out evidence
python -B -X utf8 replay_index.py --archives-sha256 f1f4ed35c3527d479ca2ec354b40cc524b59805328780dd8952d5a6f5a73a08d --manifest-sha256 0239ec7cff0344a52446d2171059c89e3f60f047b6f55360a8f328b5dfa7ca01
python -B -X utf8 l2/analyze.py --manifest-sha256 0239ec7cff0344a52446d2171059c89e3f60f047b6f55360a8f328b5dfa7ca01 --out l2/strict
python -B -X utf8 l2/diagnose.py --manifest-sha256 0239ec7cff0344a52446d2171059c89e3f60f047b6f55360a8f328b5dfa7ca01 --check
```
