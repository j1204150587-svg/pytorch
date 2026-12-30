# 临时缓冲区跨流调度的正式 A/B

[预登记与门槛](plan.md) · [排程](paired_sc.py) · [逐卡复算](paired_summary_sc.py) · [全关审计](audit_direct.py) · [独立诊断](diag_level0_sc.py) · [模拟测试](test_sc.py)

此目录只包含执行与复核工具。正式验收以 88 主机逻辑卡 6、7 的实际原始结果为准。以下路径相对本次 scratch 实验根。检查时使用 Python 3.11 或更高版本，审计复算另需 NumPy。执行训练沿用原容器。

## 准备

1. 先完成守卫、B/S/B 的 2+3 审计、BS/SB 两序 Level2 和 4+10 短测。原始主机 watch.py 保持运行。正式组与其他采样串行，不同时派发。
2. 在本地完成 [Level2 复算](../l2/README.md)，将合格结果中的 summary.json 原样放在主机实验根的 refs/screen_level2.json。核对内部 manifest_sha256 与 archive_sha256 能在 sample.out 查到。请保留生成这份结论的全部原始输入和输出。
3. 将整个 formal 目录按原字节放入相同主机实验根，内含源码、两份说明与清单。以下命令做文件、流程及审计预检。自测使用临时模拟数据，dry-run 只打印排程。这两步均不使用 NPU。

```bash
sha256sum -c formal/formal.sha256
sha256sum -c scratch.sha256 protocol.sha256 frozen.sha256
python3 -B formal/test_sc.py -v
python3 -B formal/paired_sc.py bs --stage all --dry-run
python3 -B formal/paired_sc.py bs --stage all --preflight
```

## 正式运行

只有筛选通过才执行下列一组。运行前和每次退出后，保留主机日志与退出码。每次调度自动取得 batch_addr.sh 锁。每腿沿用原有 wait_idle、launch、npu-smi、进程及设备独占检查。原始训练及 DeepSpeed 不变。

```bash
python3 -B formal/paired_sc.py bs --stage all
```

参数 --stage 可取 aa、steady、phase、profile、all。aa 包含本组所需的全部稳态与分段先验。all 只在上一个阶段通过时继续。中途停止时按原命令续测，将沿用清单内已接受的区组。若只是临时排程暂停，在新运行开始前放置 STOP 即阻止新任务。已经写入清单且标为 running 的区组在恢复时按整对中断处理。异常时先查原始日志，不要覆盖原件或更换分母。

正常退出可能表示在正式分段或 Level0 前停止。先读 paired_bs_summary.csv 的 timing、attribution、free_limit、verdict，再核对 paired_bs.json 的 attempts 和 blocks。

- timing_unconfirmed 表示计时未通过，停止该候选。
- input_confounded 表示独立分段发现造数贡献未排除，按下节只采诊断。
- incomplete 表示结果不足以判断。free_limit_failed 表示至少一卡超出占比上限。
- screen_passed_review_correctness_and_traces 表示通过数值门槛与配对统计筛选。仍须人工检查归因、运行覆盖和相关 trace，确认后才转到 direct。该字段单独不能证明训练目标达标。

## 独立诊断

仅在 timing 通过且已判 input_confounded、从未尝试正式 Level0 时使用。组名 bs 或 direct 必须指向原失败记录。下例采集两序独立诊断。诊断重放不修改任何正式 CSV，无八列表和正式收益判定。

```bash
python3 -B formal/diag_level0_sc.py --group bs --preflight
python3 -B formal/diag_level0_sc.py --group bs --run
```

## 全关直比

bs 完成且通过全部判据才启动全关审计。下列脚本仅新增 va1、va2 两次 2+3，分别和已冻结的 vs 比对。A 的两张卡各有 140 帧回到关闭路径。由原容器执行 [audit_direct.py](audit_direct.py) 生成 audit_direct.json。该审计文件保留 A/A、两次 A/S 的逐 rank 明细。若审计文件已经形成，请用 --check 复核，不要重新创建。

```bash
bash formal/audit_direct.sh
python3 -B formal/paired_sc.py direct --stage all --preflight
python3 -B formal/paired_sc.py direct --stage all
```

direct 沿用上一组相同文件指纹，另起同库全关先验与配对。其 paired_direct_summary.csv 中 all_off_reference 为真，numeric_target_only 仅指 10× 和双卡 Free 这两项数值。正式目标还须满足归因与正确性约束。若 direct 仅输入归因失败，则将独立诊断命令的组名改为 direct。

## 归档与复算

保留 formal 目录、V4 构建和源码收据、原始审计样本、所有开关与校验文件、启动命令、短测和 Level2 证据、health.csv、各次训练的设备采样与退出状态、原始运行输出、各组的全部失败尝试和状态清单。按原方案打包并验收摘要后，在解出的 evidence 根执行以下命令。离线复算无需设备、权重或 ELF。--check-only 重新计算本组所有表并逐字节匹配原 CSV，--out 则另行写入复算目录。

```bash
sha256sum -c formal/formal.sha256
python -B -X utf8 formal/paired_summary_sc.py bs --check-only
python -B -X utf8 formal/paired_summary_sc.py bs --out ../replay_bs
```

只对实际完成的组执行以下命令。若有独立诊断，只重放对应组。

```bash
python -B -X utf8 formal/audit_direct.py --check
python -B -X utf8 formal/paired_summary_sc.py direct --check-only
python -B -X utf8 formal/diag_level0_sc.py --group bs --root . --replay --out ../replay_diag_bs
```

原始外部观察器区分 make_batch、形状统计、H2D、清零、查表、前向、反向和两类更新，仅从第 11–60 步计算分段均值。健康采样使用清单写入的原始文件时间，避免受解压时间影响。计时始终包括造数。独立 Level0 还会检查 profiler_info 中的 Level0 及三步等待与三步采样。不得把观测模式的速度作为正式吞吐。

| 文件后缀 | 含义 |
|---|---|
| legs、pairs、summary | 运行环境、双卡同步秒数、逐对倍率、汇总与判定 |
| phase、control_batch、attribution | 各卡无 profiler 分段、先验波动、正反方向及均值的造数判定 |
| health、excluded | 逐运行逐卡采样窗与干扰，排除区组及原因。没有排除时不生成 excluded |
| steps、levels、eight | 正式 Level0 逐步、同卡六步合并和八列对照。只在对应阶段有数据时输出 |

CSV 中 a 和 b 是同一对的前后对照栏，具体实验臂以 pair 和运行名为准。八列表另带 pair、device 两个定位字段。diag 诊断单独使用 diag_组名_level0 前缀，只生成 .json、逐步表和分卡汇总表。
