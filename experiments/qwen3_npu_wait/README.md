# NPU 跨流事件登记等待实验

**固定复现模型实测，只确认同步调用线程的 CPU 用时缩短。** 双卡稳态吞吐未通过配对和造数归因。实验分支默认关闭，不作为训练加速交付。没有更改模型、算子、输入、精度或通信。

## 实现

[gate.patch](event_native/gate.patch) 作用于 TorchNPU 2.10 的 NPUEvent::synchronize 和 NPUEventManager。提交队列开启时，同步先等待记录任务完成登记。原路径循环拿锁和查表。新路径在原锁下加入等待表，在锁外用 AArch64 LDAXR、WFE 与 CNTVCTSS_EL0 做短等待，超过预算则用 Linux 私有 futex。计数归零时定向通知，清表时通知全部。醒来后回到锁内复查原谓词，保留最后的 aclrtSynchronizeEvent。

- 仅 Linux AArch64 且有 EVTSTRM、ECV 时令 `TORCH_NPU_RECORD_GATE=1` 生效。未设置或显式 0 保留轮询。20 μs 是短等预算的检查值，20 ms 是每次 futex 的超时。两者都不是总等待上限。
- `TORCH_NPU_RECORD_AUDIT=1` 只用于计数。独立 4+10 含预热计数，双卡旧路径未命中查询 112,128,881 和 103,040,744 次。新路径短等直接完成均为零，futex 成功返回 13 和 12 次。实测 CPU 降低主要来自长等待让出 CPU。不能据此宣称鲲鹏独有加速。
- [隔离测试](event_native/test.cpp)覆盖 800 个等待任务、虚假唤醒、重新登记、多等待者与清表。微测只验证通知到返回的耗时，依赖原主机可用 CPU 242 和 248。模型中的等待分布与微测不同。

## 复现依赖

对应 PTA 提交 `38e483ee79ec8a3286517808740a811c0f0ae66c`、op-plugin `eaf6b55812a1998a4a40e485e3b2861a40e9c2f6` 和原五项同库版本。基线库 SHA-256 为 `cc3bf1add132ec7a8fdf8a8950ebed29820d29e04abcad2621ee1b6c97f1fe64`。在单独的源码副本中先执行以下命令。ARCHIVE 指本目录绝对路径。

```bash
git apply --check "$ARCHIVE/event_native/gate.patch"
git apply "$ARCHIVE/event_native/gate.patch"
c++ -std=c++17 -O2 -Wall -Wextra -pthread -Itorch_npu/csrc/core/npu "$ARCHIVE/event_native/test.cpp" -o "$ARCHIVE/event_native/test"
TORCH_NPU_RECORD_GATE=1 timeout 60 "$ARCHIVE/event_native/test"
cp torch_npu/csrc/core/npu/RecordGate.h "$ARCHIVE/event_native/"
cd "$ARCHIVE"
bash event_native/cpu_wait.sh build
bash event_native/cpu_wait.sh measure
```

训练验证使用原编译参数替换两个编译单元并重新链接。原库重编哈希匹配，同库 A、D、G 共用实验库 `0f855767a6fd1a1826eb49ea4b6351a83b2af6615d99bd9bb74519f34cf16b7c`，两库均导出 6,942 个符号。原环境用 five 与 event_pkg 分别指向原库和实验包，启动片段会校验哈希。变更工具链须另行建立配对基线。归档未提供二进制、依赖、权重或生产轮。发布前应全量重编依赖该头文件的单元，细分系统调用错误与异常清理路径并回归其他平台。

实验中固定启用 [D 的回压跨流重算](../checkpoint_side_stream/README.md)。使用 [PyTorch 2.10](https://github.com/pytorch/pytorch/commit/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0) 的原生 torch/utils/checkpoint.py，SHA-256 为 `b6ac0745d58fc891f0f741b433e4fdd59efb1e9fe991c6b3f2b8fc460f7d5d7a`。进度生成器调用父提交的 D，实现同文件对照。以下命令在本目录执行，TORCH_SRC 指定 PyTorch 源码根目录。

```bash
mkdir -p overlay
cp ../checkpoint_side_stream/overlay/sitecustomize.py overlay/
PYTHONPATH=../checkpoint_side_stream/ckpt_dev python3 -B ckpt_dev/patch_progress.py "$TORCH_SRC/torch/utils/checkpoint.py" overlay/checkpoint_progress.py
echo "48fe02bd0b3423f91b9669aacf57000aa60e788e51b94d4c94208d1398c452cd  overlay/checkpoint_progress.py" | sha256sum -c -
```

沿用 [Qwen3_3B_A0.6B 规模代理](https://github.com/j1204150587-svg/Focus/tree/0deeec55e302d9a215723ef8b274ffd346ca4e1f/客户/JD/穿刺/复测/Qwen3-3B-A0.6B) 的训练入口和参数，双卡 6、7，17 表，BF16 ZeRO-1，seed 1234，每卡每步 1,024，逐层非重入 checkpoint。需要原 2.10 训练环境、TASK_QUEUE_ENABLE=1、PER_STREAM_QUEUE=0、MULTI_STREAM_MEMORY_REUSE=1，原五项全关。

1. 在原 runner 的独立工作目录用 `mode=steady` 分别 source [variant-evoff.sh](variant-evoff.sh) 与 [variant-evon.sh](variant-evon.sh)，然后在相同环境启动原训练。D 与 G 只有 TORCH_NPU_RECORD_GATE 不同，TORCH_NPU_CKPT_PROGRESS 均为 0。只适用于经过审计的单设备、单工作线程、共享参数与输入只读、顺序非重入重算路径。全关 A 关闭 D 与 G。
2. 计数和数值审计单独跑。测 CPU 时执行 `bash event_probe/build.sh`，再用 `mode=short` 分别 source variant-offprobe.sh 和 variant-onprobe.sh。按 D、G、G、D 四次，沿用 runner 在当前目录输出 ep1a、ep1b、ep2b、ep2a 各自的 .log 与 .exit 文件。执行 `python3 -B event_report.py ep1a ep1b ep2b ep2a` 复算逐次同步。再执行 `python3 -B event_breakdown.py ep1a ep1b ep2b ep2a` 生成同步窗口汇总。无需设备时用 `python3 -B check_cpu_result.py` 复核归档 CSV。该探针仅供隔离诊断，正式计时不加载。
3. [独立分段](measurements/event_short.csv)和[整段同步](measurements/sync_windows.csv)只汇总 ep1a、ep1b、ep2b、ep2a 各自预热后 10 步。D、G 各按两卡两序等权，整段同步线程 CPU 从 336.59 降至 137.69 ms/步，约节省 59.1%。进入 ACL 前 CPU 降约 99.83%。每步 27 次同步的设备等待仍在，未测整机功耗或跨主机收益。
4. 无 profiler 预热 10 步，窗口首尾同步 50 步。全关 A/A 两次，A D G 与 G D A 两轮。每腿样本吞吐为 102400 除以慢 rank 的同步秒数。[四对增量](measurements/paired_evt_warm_pairs.csv)的中位数为 −0.1555%，全关 A/A 波动 0.4731%，平均步时 3847.872 → 3850.233 ms。卡 6 的独立 make_batch 表观缩短 7.9765 ms，超过 A/A 极差 0.0686 ms。[独立 Level0](measurements/paired_evt_warm_levels.csv)两序合并第 4–6 步，Free 每步均值卡 6 从 69.426 降至 68.755 ms，卡 7 从 65.727 降至 64.014 ms。占比用各卡 ΣFree / ΣStage。
5. 原库另一组关掉事件等待，只将 D 的 TORCH_NPU_CKPT_PROGRESS 改为 80,90 或 75,90。前者使主流取回 80% 时的事件约束辅助流保存到 90% 后的进度，后者提前到 75%。四对增量中位数分别为 +0.3226%、+0.1472%，正反序稳定性未通过。两种配置互斥，不与 G 叠加。
