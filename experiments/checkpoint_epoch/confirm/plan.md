# 安全修补版 SCRATCH 的独立配对与复算

2026-12-31 正式测量前登记。沿用 [安全修补复验](../safety_plan.md) 及 [原输入约束](../plan.md)。仅使用 epoch 目录及本次归档。旧 scratch 数据保留原判，禁止移入本次试验。EPOCH 仅在前置审计 T 以及前序独立实验开启。正式五项均为 00000，EPOCH、INTEGRAL、DEMAND、REUSE_READY、PROGRESS 均显式关闭。安全修补后的 SCRATCH 仍内部按需激活。

所有命令在 epoch 根执行。先核对 `sha256sum --quiet -c scratch.sha256 protocol.sha256 frozen.sha256 confirm/input.sha256`。保持原双卡 6、7 的互斥、设备快照、训练中进程抽样和 watch.py 主机采样，串行运行。任何 STOP 或原件不符都应停止。样本、形状顺序、实际模型、TorchNPU ELF、版本、开关、未跳步与数值检查沿用初筛及原正式脚本。保留所有 rank 原件、排除记录和控制波动。独立审计比较两臂之间各项 loss、梯度、更新和审计样本，保留实际哈希差异。不能把零跳步扩展解释为验证过溢出分支。

| 组 | 对照 | 候选 | 两次稳态自比的臂 | 四次分段自比的臂 | 完整运行次数 |
|---|---|---|---|---|---:|
| bs | B，D+R | S，D+R+SCRATCH | A、B | A、B | 32 |
| direct | A，全关 | S，D+R+SCRATCH | A | A | 26 |
| solo | A，全关 | O，仅 SCRATCH | A | A | 26 |
| ds | A，全关 | D+SCRATCH，无 R | A | A | 26 |

D 指非重入 checkpoint 跨流重算与回压上限 2，R 指 PTA 通信输入暂存。上表次数含 Level0，不含审计、短测、异常及重试。只用 bs 评价安全补丁版 SCRATCH 在 D+R 上的增量。direct 是全部合开的独立全关直比。solo 与 ds 仅在具有独立实现依据时启用。每一组独立计时，禁止跨组拼接分母或叠加收益。

## 固定流程

1. 检查 B、S、T 守卫和 vb、vs1、vt、vs2 数值与命中。两个 S 是安全修补版，T 只用于独立 EPOCH 审计。复核 bs_l2 下 cdb、cds、cd2s、cd2b 共 24 件原始文件，四个方向与卡的组合都必须核时间并集缩短，672 帧全部通过结构检查。
2. `python3 -B confirm/short.py --run` 独立执行 x1b x1s 和 x2s x2b 两序 4+10，按保留的原始完成时刻和同步时长内缩 5 秒，每卡至少 4 个采样。缺样或同卡主缺页增量 ≥50 且读盘量 ≥1 MiB 时整对保留，依次用 y、z 重测，固定首个健康对。进程不一致或计数重置停止。两序吞吐均需严格增加超过 0.2%。运行 `python3 -B confirm/short.py --check` 逐字节复核 attempts、windows、selected 三张表。
3. 正式每臂独立预热 10 步，首尾同步测量 50 步，按慢卡秒数乘 20 计算 ms/步，102400 除以该秒数为样本/秒。稳态关闭观测和 profiler，分段仅用于核对归因。先 A/A 再 B/B 稳态，随后 A1 A2、B1 B2、A3 A4、B3 B4 分段。相对 A 的组略去所有 B/B。每两次一组。先验每组峰谷变化超过 2%，或后续控制臂相对相同模式与相同臂的全部先验均值偏离超过 2%，均排除整对。原窗口首尾各内缩 5 秒，逐卡同一工作进程至少 30 个采样。主缺页与读盘判据同短测。外部进程、采集不全、漂移或干扰均保留，按相同方向重测整对。每区组最多重测两次，中断同样计入预算，正确性或环境检查异常停查。
4. 稳态顺序为正反正反。候选吞吐相对同对对照的中位提升必须严格超过 0.2% 与各臂稳态自比峰谷变化的最大值，至少三对为正，两个方向中位数均为正。如未通过，保留 timing_unconfirmed。
5. 分段独立正反正反。逐卡按四次各 50 步造数均值的极差计算本臂上限，bs 取 A、B 中较小者。两次正序平均缩短、两次反序平均缩短和四对平均缩短都不得超过该卡上限。phase_pairs 逐对保留两臂时长、差值及是否超限。attribution 保留全部先验和三个均值。first2_limit 永远用每臂最早两次的绝对差，first2_within 在该门槛下检查四对平均及两个方向均值，first2_pairs_within 同时仅用最早的正反两对，均作灵敏度参考。未过正式造数门则保留 input_confounded，禁止删对、挑样、扣除造数，或把诊断填入正式八列。
6. 正式通过计时和分段后，独立 Level0 正反各一对，每卡每臂第 4–6 步共 6 步，取毫秒均值和 ΣFree / ΣStage。各候选卡占比上限 70%。未过则 free_limit_failed。只有 direct 全关直比的稳态吞吐中位倍率 ≥10×、两卡 Free 和所有正确性及归因复核均通过才可判断目标。脚本通过仍需人工复核。

## 调度与复算

```bash
python3 -B confirm/paired_sc.py bs --stage all --dry-run
python3 -B confirm/paired_sc.py bs --stage all --preflight
python3 -B confirm/paired_sc.py bs --stage all
python3 -B confirm/paired_summary_sc.py bs --check-only
```

阶段 aa、steady、phase、profile、all 可分段调度。终局用 --check-only 按原始数据重算全部已登记 CSV，未完结拒绝通过。离线可额外指定 --root 指向解包目录，或使用 --out 写入独立目录。只对 input_confounded 执行下列诊断，保留正式结论。

```bash
python3 -B confirm/diag_level0_sc.py --group bs --run
python3 -B confirm/diag_level0_sc.py --group bs --check-only
```

bs 获得 screen_passed_review_correctness_and_traces 且复核通过，再运行 `bash confirm/audit_direct.sh direct`。新增 va1、va2，与 vs1、vs2 做 6 组审计比较。带 NumPy 的环境可运行 `python3 -B confirm/audit_direct.py direct --check` 对照 JSON 字节。按上方相同命令把组名替换为 direct。

仅在 direct 通过、复核后且有新增实现依据时，将 confirm 下 variant-sco.sh、variant-scd.sh 同名复制到 epoch 根，核对 `sha256sum --quiet -c confirm/supplement.sha256`。每个拟启用组须先写 confirm/solo_trigger.json 或 confirm/ds_trigger.json，包含 group、arm（sco 或 scd）、direct_sha256 与 direct_summary_sha256（paired_direct.json 及 paired_direct_summary.csv 的摘要），以及 evidence、mechanism、falsifier 三项实质性说明。缺少触发依据时保持未测。用 `bash confirm/audit_direct.sh solo` 或 `bash confirm/audit_direct.sh ds` 各新增两次 2+3 审计，与已保留的 va1、va2 做六组比较。其余命令按独立组名复用。
