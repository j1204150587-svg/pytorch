# PREFIX 独立长窗协议

2026-12-31 长窗前登记。移植既有长窗协议，只用本批原始数据。[独立门槛](../protocol.md)和[双卡配置与适用边界](../plan.md)保持不变。复算依据为本组原始取证。测试脚本 test_prefix.py 仅在内存中翻转实测位图和计数，避免改写原始记录。独立开关的 CPU 小图只用于验证分派、清理和梯度。原五项均为 00000，旧 INTEGRAL、REUSE_READY、DEMAND、SCRATCH、EPOCH、RETIRE、PROGRESS、FIRST_NODE 全关。D 为跨流重算与回压上限 2，R 为 HCCL 只读输入暂存，PREFIX 为本次提前记录依赖并将独立浮点工厂和写入移到辅助流的开关。PRIVATE 在所有臂都显式关闭。D 和 PREFIX 互不依赖。[CPU 试验](test_independent.py)按各臂实际配置模拟流，核对后向重算、独立浮点分派、结果和输入梯度。不能替代实机审计。

|组|对照|候选|稳态自比每臂两次|分段自比每臂四次|无排除且通过全部门槛的运行次数|
|---|---|---|---|---|---:|
|bf|B，D+R|F，D+R+PREFIX|A、B|A、B|32|
|direct|A，全关|F，D+R+PREFIX|A|A|26|
|solo|A，全关|O，仅 PREFIX|A|A|26|
|dp|A，全关|D+PREFIX，关闭 R|A|A|26|

表中含 Level0，不含独立审计、短测、异常及重试。每个区组单独计时，不跨组拼接分母或叠加收益。所有命令在 PREFIX 实验根目录执行，保留设备锁、映射、进程快照与原 watch.py，卡 6、7 串行。校验相同输入顺序、种子、ELF、开关、形状、无跳步和全部原始记录，发现 STOP 或摘要异常即停止。

## 固定流程

1. B、F 各自的双卡守卫与 vb1、vf、vb2 三次 2+3 数值及激活审计全部通过。F 每卡五步 140 帧，第 2–5 步每帧两次浮点工厂、一次私有写入、一对等待和汇合。首步 28 帧必须一致，可完整、仅一次工厂或全部回退。按实机工厂与写入位图逐项复算，交叉核对 140 帧登记、各自算子分派和等待。B 的 PREFIX 分派及两臂的 PRIVATE 分派均为零。审计特例只限首步，不套用到独立 Level2 和稳态。R 只在卡 7 每步命中一次。D 每卡每步 28 次重算、140 次输入和 1,680 次取回登记。逐组、逐卡按初筛限制核对 loss、logits、梯度、更新和两组优化器状态抽样。保留全表哈希差异。无跳步不表示注入过溢出。
2. 在 db、df、d2f、d2b 四次独立 Level2 共 24 份文件中核对 672 帧与物理任务。两卡两序均须前窗缩短且整步核并集缩短超过 7.6 ms。两序独立短测每臂 4+10，预先固定 s1b s1f 和 s2f s2b。按每次原始完成时刻和同步时长首尾内缩 5 秒，每卡至少 4 个采样。缺样或同卡主缺页增量 ≥50 且读盘量 ≥1 MiB 时保留整对，依次用 t、u 同序重测，取首个健康对。每对吞吐增幅必须严格超过 0.2%。进入长窗前由 rescreen/clean.py --check 逐字节复核全部短测表。
3. 正式每臂独立预热 10 步，首尾同步测量 50 步，按慢卡秒数乘 20 计算 ms/步，102400 除以该秒数为样本/秒。稳态关闭观测和 profiler，分段仅用于核对归因。先 A/A 再 B/B 稳态，随后 A1 A2、B1 B2、A3 A4、B3 B4 分段。相对 A 的组略去所有 B/B。每两次一组。先验每组峰谷变化超过 2%，或后续控制臂相对相同模式与相同臂的全部先验均值偏离超过 2%，均排除整对。原窗口首尾各内缩 5 秒，逐卡同一工作进程至少 30 个采样。主缺页与读盘判据同短测。外部进程、采集不全、漂移或干扰均保留，按相同方向重测整对。每区组最多重测两次，中断同样计入预算，正确性或环境检查异常停查。
4. 稳态顺序为正反正反。候选吞吐相对同对对照的中位提升必须严格超过 0.2% 与各臂稳态自比峰谷变化的最大值，至少三对为正，两个方向中位数均为正。如未通过，保留 timing_unconfirmed。
5. 分段独立正反正反。逐卡按四次各 50 步造数均值的极差计算本臂上限，bf 取 A、B 中较小者。两次正序平均缩短、两次反序平均缩短和四对平均缩短都不得超过该卡上限。phase_pairs 逐对保留两臂时长、差值及是否超限。attribution 保留全部先验和三个均值。first2_limit 永远用每臂最早两次的绝对差，first2_within 在该门槛下检查四对平均及两个方向均值，first2_pairs_within 同时仅用最早的正反两对，均作灵敏度参考。未过正式造数门则保留 input_confounded，禁止删对、挑样、扣除造数，或把诊断填入正式八列。
6. 正式通过计时和分段后，独立 Level0 正反各一对，每卡每臂第 4–6 步共 6 步，取毫秒均值和 ΣFree / ΣStage。各候选卡占比上限 70%。未过则 free_limit_failed。只有 direct 全关直比的稳态吞吐中位倍率 ≥10×、两卡 Free 和所有正确性及归因复核均通过才可判断目标。脚本通过仍需人工复核。

## 调度与复算

先将 confirm/variant-sca.sh 同名复制到根。保留开跑前的 confirm/input.sha256，其中必须包含本目录的脚本、计划、补充清单、根 variant-sca.sh、rescreen/clean.py 及 rescreen/input.sha256。confirm/supplement.sha256 为后续的根 variant-sco.sh 和 variant-scd.sh 两个文件的摘要。下列 --stage all 无其他参数时才会启动正式调度。根目录入口 bash formal_entry.sh bf 还会核验前序状态和 watch，串行检查复算结果，遇到 input_confounded 才调度独立 Level0 诊断。正式执行前须已按本轮 L2 结构分析得到 refs/prefix_check.json，并已有通过判定的原始短测数据。

```bash
sha256sum --quiet -c scratch.sha256 protocol.sha256 frozen.sha256 confirm/input.sha256
python3 -B confirm/test_sc.py
python3 -B confirm/test_prefix.py
python3 -B confirm/paired_sc.py bf --stage all --dry-run
python3 -B confirm/paired_sc.py bf --stage all --preflight
python3 -B confirm/paired_sc.py bf --stage all
python3 -B confirm/paired_summary_sc.py bf --check-only
```

[调度器](paired_sc.py)支持 aa、steady、phase、profile、all 阶段。[复算器](paired_summary_sc.py)可用 --root 指向解包目录，--check-only 在内存重建所有表格并逐字节核对，未完结拒绝通过。使用 --out 可单独导出到其他目录。仅当 input_confounded 时允许单独执行下列 Level0 诊断，保留正式判定。

```bash
python3 -B confirm/diag_level0_sc.py --group bf --run
python3 -B confirm/diag_level0_sc.py --group bf --check-only
```

bf 获得 screen_passed_review_correctness_and_traces 并人工复核通过后，用 bash confirm/audit_direct.sh direct 增跑 va1、va2 和 vf2，与原 vf 组成四次审计，检查六组两两差异。安装 NumPy 的同一环境可运行 python3 -B confirm/audit_direct.py direct --check 核对 JSON。将上面调度和复算的组名换为 direct，按相同门槛独立验证。

direct 达标于本组收益、Free 及归因门槛且经人工复核后，若启动 solo 或 dp，先把 confirm/variant-sco.sh 和 confirm/variant-scd.sh 同名复制到根，校验 confirm/supplement.sha256。分别写入 confirm/solo_trigger.json 或 confirm/dp_trigger.json，含 group、arm（sco 或 scd）、direct_sha256、direct_summary_sha256（paired_direct.json 及 paired_direct_summary.csv 的摘要），以及 evidence、mechanism、falsifier 三项独立验证依据。运行 bash confirm/audit_direct.sh solo 或 bash confirm/audit_direct.sh dp，每组新增两次 2+3 审计，与 va1、va2 做六组检查。其余命令按组名复用。
