# 通信输出暂存正式配对

[登记与顺序](plan.md) · [数值审计](../validation_os.py) · [调度](paired_os.py) · [统计](paired_summary_os.py) · [独立诊断](diag_level0_os.py) · [离线测试](test_os.py)

## 冻结环境

实验根目录包含 `batch_addr.sh`、`run.sh`、`launch.sh`、`wait_idle.sh`、`watch.py`、`interval_health.py`、`store_profiles_addr.py`、`verify.py`、`compare.py`、`validation_os.py`、`validation/`、`formal/` 和原有证据文件。调度从该根目录执行。保持已登记的原始 `watch.py` 在宿主进程中运行。现场脚本核对映射、进程占用和设备锁。

| 文件 | SHA-256 |
|---|---|
| `slot.sha256` | `338d3bb3cd6217535fab7415a5dd08474c5e5a62bce982e5df586ff87fb1fda0` |
| `slot_pkg/torch_npu/lib/libtorch_npu.so` | `75b88c4c68898c5db6644b0cceb84e3e6f09c5275ba1fe09098360ad597a197f` |
| `overlay/checkpoint_demand.py` | `7a8bbf37f0f51064cebdfb4b1006f849817016dc398b539e67b1b97ff4e3f13a` |
| `frozen.sha256` | `9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420` |

| 臂 | 启动文件 | 跨流重算回压 D | 输入暂存 R | 输出暂存 |
|---|---|---:|---:|---:|
| A | `variant-osa.sh` | 0 | 0 | 0 |
| B | `variant-osb.sh` | 1 | 1 | 0 |
| J | `variant-osj.sh` | 1 | 1 | 1 |
| R | `variant-osr.sh` | 0 | 1 | 0 |
| T | `variant-ost.sh` | 0 | 1 | 1 |

各臂均禁用整数分流、就绪复用与按需分派。B→J 和 R→T 仅切换 `TORCH_NPU_HCCL_STAGE_OUTPUT`。计时与正式采样均关闭审计，保留 `OUTPUT_CONF` 等开关日志。单凭开关日志不能证明启用期间每一步均命中，需结合独立 2+3 审计和 Level2 证据。

## 首组 bj

先按 [原型方案](../candidate.md) 核实入选条件。使用 `validation_os.py audit bj` 在原容器生成审计。每组单独保存对应的审计文件，避免后续新增组覆盖早先的输入。若已有同名副本，沿用原件并核对摘要。

```bash
sha256sum -c slot.sha256 frozen.sha256
cp -n audit_os.json refs/audit_bj.json
cmp audit_os.json refs/audit_bj.json
python3 -B formal/paired_os.py bj --audit refs/audit_bj.json --stage all --dry-run
python3 -B formal/paired_os.py bj --audit refs/audit_bj.json --stage all --preflight
python3 -B formal/paired_os.py bj --audit refs/audit_bj.json --stage all
```

- `--dry-run` 仅列计划。预检核对主清单、启动文件、审计、工作负载、两个 ELF。预检不生成训练数据，也不替代原型入选判定。其余组将组名和审计路径分别替换为 rt、aj 或 at。
- 每个 XY 需要 vx1、vx2、vy 三次训练审计。核对两个 rank、2+3、未跳步、设备独占与激活。启用 D 时每卡 140 次重算，启用 R 时卡 7 暂存 5 次，启用输出暂存时卡 6 命中 5 次。自比与两次对照到候选共三个比较，各卡各 32 项采样。最大 loss 绝对差 ≤0.001，logits 相对 L2 ≤0.01，梯度、更新和优化器状态相对 L2 ≤0.03。
- `--stage` 可选 aa、steady、phase、profile、all。每阶段自动补齐本组前置区组，计时和造数门会提前停止。bj、rt 最多依次完成 8、16、20、24 次，aj、at 为 4、12、16、20 次，不含异常重跑。
- 中断时以同一条命令续跑，只复用已验收区组。保留已排除区组和原因，原顺序重新编号，默认最多重试两次。设备进程干扰、准入失败、采样不足、控制漂移或宿主干扰按整个区组处理。其它异常先查日志。实验根下 `STOP` 会阻止下一次启动。进程返回 0 也可能是正常早停，最终查看 `paired_bj_summary.csv` 的 timing、attribution 与 verdict。

## 复核口径

- 每次稳态用慢 rank 同步秒数为分母，步时为同步秒数 × 1000 / 50，吞吐为 102400 / 同步秒数。控制自比峰谷比减一 ≤2%。稳态和分段控制臂步时相对同模式、同臂两次自比均值的偏差 ≤2%。
- 非 profiler 每个区组均保存各卡 metrics.json 的原始修改时间，用同步秒数还原区间，首尾各内缩 5 秒。每个 rank 至少 30 个有效宿主样本且只有一个工作进程。主缺页 ≥50 且读盘 ≥1 MiB 判干扰。保留采样起止、主缺页、读盘和 D 状态。离线复算只用清单中的原始时间。
- 分段提取后 50 步的 make_batch、shape、H2D、zero、lookup、forward、backward、dense_step、table_step。对照极差按每卡 A/A 和本组 B/B 或 R/R 分别计算后取较小值。aj、at 仅用同卡 A/A。只由 make_batch 触发造数归因判定，保留各方向及均值。
- Level0 使用 3+3 运行，原 CSV 的 Step 3、4、5 对应第 4、5、6 步。按卡合并正反序六步，Free、Stage、Computing 和非重叠通信以 ms/步报告。八列数据在 `paired_bj_eight.csv`，另附组别及设备标识。步时采用各臂四次均值，时间降低比例为 1−后/前，Free 占比变化为 1−后占比/前占比，分母为零时留空。
- `paired_bj.json` 保存冻结摘要、重试及原始时间。保留其引用的相对路径、正式 CSV、各次训练日志、设备采样、运行时 JSON、`health.csv`、审计及原始 trace。归档中 ELF 可独立保存，离线需保留其摘要和真实加载日志。

## 诊断与离线复算

仅在正式结论为 `input_confounded` 且尚未尝试正式 Level0 时，可独立采集正反两序。诊断不更改正式判定，也不生成正式八列表。

```bash
python3 -B formal/diag_level0_os.py --group bj --preflight
python3 -B formal/diag_level0_os.py --group bj --run
```

以下命令从已解包证据根执行。诊断复算只适用于已有独立诊断清单的组。

```bash
python -B -X utf8 formal/test_os.py -v
python -B -X utf8 formal/paired_summary_os.py bj --root . --out replay
python -B -X utf8 formal/diag_level0_os.py --group bj --replay --root . --out replay_diag
```

离线测试使用临时目录和构造数据，验证调度、审计拒绝、漂移、门槛、造数、独立诊断、Free 限制和中断复算。所有正式数据均需来自原始运行记录。
