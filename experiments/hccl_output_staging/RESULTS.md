# 双卡 Qwen3 训练中的 AllGather 输出暂存

**设备窗口确实缩短，未确认新增训练收益。** B 已开启重算回压和只读通信输入暂存。J 再开 PTA 输出暂存。长窗四对平均步时缩短 9.162 ms，吞吐中位数提高 0.3581%。独立分段中两卡的造数缩短都超过预定波动范围，保留 `input_confounded` 判定。两次 Level2 的原始完整队列检查也都未通过。此原型默认关闭，未并入已验证组合。

## 原型和适用边界

[实测代码 5707d9cc](https://github.com/j1204150587-svg/pytorch/commit/5707d9cc9ec1bd605784bb1e735541f539c015f9) · [基底 ea785351](https://github.com/j1204150587-svg/pytorch/commit/ea785351a5f43f4da91b9eb6425f4e2a56089ed2) · [重算文件 28aff864](https://github.com/j1204150587-svg/pytorch/commit/28aff864abaeefbcb1dd43324b288e0941944acb) · [守卫](GUARD.md) · [原型登记](candidate.md) · [补充复核规则](control_plan.md) · [长窗性质](bench_scope.md) · [配对方案](formal/plan.md)

固定复现模型实测，逻辑卡 6、7，原容器和训练脚本，原进程亲和与设备锁。Qwen3_3B_A0.6B 规模复现，28 层、32 个专家、Top-5、17 张分片表，每卡 1,024，seed 1234，双 rank，BF16 ZeRO-1，FP32 梯度累积和通信，overlap_comm 关闭。PyTorch 2.10.0+cpu、TorchNPU 2.10.0.post6+git38e483e.hstu5.default1 的独立重编副本、CANN 9.1.0、DeepSpeed 0.19.3。任务队列 1、按流队列 0、跨流内存复用 1、HCCL HOST，五项 00000。两臂使用同一份 ELF 75b88c4c68898c5db6644b0cceb84e3e6f09c5275ba1fe09098360ad597a197f 和 checkpoint 7a8bbf37f0f51064cebdfb4b1006f849817016dc398b539e67b1b97ff4e3f13a。

- B、J 均开 TORCH_NPU_CKPT_SIDE_STREAM，回压上限 2，TORCH_NPU_HCCL_STAGE_INPUT=1。整数分流、按需启用、就绪复用和进度等待均关。只将 TORCH_NPU_HCCL_STAGE_OUTPUT 从 0 切到 1。全关 A 额外关闭重算与输入暂存，仅用于自比。
- BF16_Optimizer.update_lp_params 调用 c10d::_allgather_base_，每卡每步一次。卡 6 的 512 B 对齐本地输入与原址输出完全共用本地槽。对满足条件的大 BF16 分片，ProcessGroupHCCL 在 HCCL 内部改用偏移 64 B 的临时输出，仍执行完整通信，原完成事件之前在通信流上仅把远端分片搬回。原输出、原 Work 和原调用者的等待都保留，额外占用约 6.02 GB，卡 6 新增一次原生 copy_。没有减少通信量或改变计算实现。
- 独立通信每笔加屏障，计入输入和回搬。20 笔慢端中位数从 72.345 降至 63.081 ms。另一个进程保持同样的回搬量，临时偏移 0 和 64 B 分别为 77.527 和 63.220 ms。余数 16 和 112 的外部长度回退，未推广。详见[独立结果](confirm_summary.csv)。
- 双卡 18 例独立测试中，J 卡 6 的 6 个合格用例命中，其余回退。2+3 训练中，J 卡 6 每步命中一次，卡 7 每步输入暂存一次，双卡各重算 28 次。loss、logits、抽样更新及优化器状态差为零。卡 7 最大抽样梯度相对 L2 差 7.27×10⁻¹⁰，同组 B 自比也有相同差值，第二次 B 与 J 为零。侧表全量更新哈希有差异，不能声称逐位一致。没有跳步，未注入异常。[命中](hits_os.csv) · [数值](numeric_os.csv)

## 配对计时和造数

每次 10 步预热，无 profiler，首尾同步 50 步，含造数。样本/s 为 102,400 除以两卡同步耗时的较大值。A/A 和 B/B 吞吐极差分别为 0.0138%、0.1531%。门槛为 0.2%。下列[正式长度诊断](evidence/paired_bj_pairs.csv)保留所有有效对，未对步时扣除造数。

| 顺序 | B ms/步 | J ms/步 | B 样本/s | J 样本/s | 吞吐变化 |
|---|---:|---:|---:|---:|---:|
| BJ | 3819.845 | 3798.177 | 536.147 | 539.206 | +0.5705% |
| JB | 3811.560 | 3823.741 | 537.313 | 535.601 | −0.3186% |
| BJ | 3802.853 | 3792.662 | 538.543 | 539.990 | +0.2687% |
| JB | 3808.387 | 3791.418 | 537.760 | 540.167 | +0.4476% |

B、J 均值分别为 3810.661 和 3801.499 ms/步，537.441 和 538.741 样本/s。正反序增幅中位数分别为 0.4196%、0.0645%。最初 B/B 的首腿收到 SIGTERM，第二次检测到外部设备进程，未使用中断的两次记录。第三对首次 J 的 rank 0 在预设区间内有 58 次主缺页并读盘 4,587,520 B，按原规则整对重测。详见[排除表](evidence/paired_bj_excluded.csv)和[主机核对](evidence/paired_bj_health.csv)。

[独立分段](evidence/paired_bj_attribution.csv)同为 10+50。下表为 B 减 J，单位 ms/步。正数表示 J 缩短。造数上限取该卡 A/A 和 B/B 极差中的较小值。两卡稠密更新均缩短，但不能排除造数贡献，故未扩展到 PTA 和全关组合。

| 卡 | 造数上限 | 正序造数 | 反序造数 | 造数均值变化 | H2D 均值变化 | 稠密更新均值变化 |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 0.973 | +1.587 | +2.117 | +1.852 | −0.509 | +10.111 |
| 7 | 0.327 | +15.042 | −11.560 | +1.741 | −0.796 | +17.427 |

## 提交与设备路径

独立 Level2 第 4–6 步。每一步先取两卡对应区间时长的最大值，再对三步求均值。以下均从主流原 Cast 结束算起，含 J 新增的约 5 ms 远端片复制，单位 ms。[设备对照](l2/replay/j_gates.csv) · [逐步时窗](l2/replay/j_windows.csv) · [调用分布](l2/latency.csv)

| 顺序 | B 至等待结束 | J 至等待结束 | 缩短 | B 至两写结束 | J 至两写结束 | 缩短 |
|---|---:|---:|---:|---:|---:|---:|
| BJ |72.172|62.749|9.423|88.219|78.791|9.428|
| JB |72.209|62.976|9.233|88.264|79.036|9.227|

卡 6 的 SIO 累计从约 61.48 降至 43.62–43.66 ms，辅流本地搬移从约 32.14 增至 43.56–43.60 ms。两流存在重叠，不能相加。原 HCCL 时长下降约 14 ms。Host c10d 入口均值从约 91 µs 升至 1.80–1.96 ms，设备开始时提交已经提前至少数十毫秒。局部收益来自通信缓冲管理，未证明单次 Host 下发或鲲鹏指令提速。

[原始检查](l2/replay/j_summary.json)两次均为失败。正序三步卡 6、7 的入队增量分别为 +5、+1，反序 +2、+1。卡 6 每步新发一个回搬，额外差异在两个仅提交销毁的线程。[独立复核](l2/control/four/comparison.csv)把四次运行的 2,311 次销毁逐一回查，均未发现关联设备任务。保留主线程与计算生产线程发出的销毁后，除预计的回搬外，ACL、记录、等待、通信及逐流物理任务序列可对齐。不以补充复核替代原始门槛。

## 独立 Level0

因造数检查未通过，另按 BJ、JB 两序进行诊断，每次只取第 4–6 步，共每卡每臂六步。下表时间均为 ms/步，比例为同卡 ΣFree / ΣStage。[原始摘录](evidence/diag_bj_level0_steps.csv) · [分卡结果](evidence/diag_bj_level0_levels.csv) · [空档交集](level0_detail.csv) · [超过 1 ms 的记录](level0_gaps.csv)

| 臂 | 卡 | Free | Stage | Computing | 非重叠通信 | Free 占比 |
|---|---:|---:|---:|---:|---:|---:|
| B | 6 | 65.993 | 3717.081 | 3466.874 | 184.214 | 1.77541% |
| J | 6 | 92.712 | 3744.213 | 3480.463 | 171.038 | 2.47615% |
| B | 7 | 103.032 | 3747.918 | 3472.795 | 172.090 | 2.74905% |
| J | 7 | 66.785 | 3706.928 | 3479.665 | 160.479 | 1.80162% |

未被计算覆盖的通信分别缩短 13.176、11.611 ms。卡 6 的 Free 增加 26.719 ms，卡 7 减少 36.247 ms。逐窗核对 Free，trace 与原 CSV 的最大差为 269 ns。所有 24 个窗口的 Free 与 AllGather 本身交集为零。反序 J 卡 6 和 B 卡 7 的第 4 步各有两段超过 160 ms 的空档，大部分位于输入作用域。该作用域也包含 H2D。拆分造数另用前述无 profiler 跟踪。仅作敏感性分析，第 5、6 步两卡 Free 均值分别从 6.112、6.163 ms 升至 6.425、6.527 ms。全部六步都保留，因此不能声称 Free 改善。

## 重放

[原始归档指纹](archives.sha256)的 SHA-256 为 2556a9358ea9e540d195818a389e80e64cb019d650ec39a0ff5ea97ce1e8504c。原始结果、采样包和设备日志保留在本地。使用 Python 3.11 以上及 NumPy 复算，需在本地实验根目录执行。原始代码和结果均保持独立。完整队列复核应返回 2。

```bash
python -B -X utf8 unpack_verified.py . --archives-sha256 2556a9358ea9e540d195818a389e80e64cb019d650ec39a0ff5ea97ce1e8504c --out evidence
python -B -X utf8 recheck.py --root evidence
python -B -X utf8 evidence/formal/diag_level0_os.py --group bj --replay --root evidence --out replay_diag
python -B -X utf8 review_level0.py
python -B -X utf8 l2/compare.py --root evidence --archive traces.tgz --runs db dj d2b d2j --out l2/replay
python -B -X utf8 l2/latency.py
```
