# 按需分派正式配对

[试验方案](../plan.md) · [独立审计](../validation/audit.py) · [调度](paired_dm.py) · [复算](paired_summary_dm.py) · [独立 Level0](diag_level0_dm.py) · [离线单测](test_dm.py)

在 88 主机逻辑卡 6、7 使用原训练容器和单一工作根。Qwen3_3B_A0.6B 规模代理、17 张分片表、每卡 1,024、seed 1234、双 rank BF16 ZeRO-1、PyTorch 2.10、原五项 00000、同一 v4 TorchNPU ELF、同一 checkpoint_demand.py。保留模型、输入顺序、CPU 亲和性和原设备锁。

## 分组与归因

| 组 | 先验对照 | 稳态顺序 | 至稳态结束腿数 | 至分段结束腿数 | 完整腿数 |
|---|---|---|---:|---:|---:|
| be | A/A，B/B | BE EB BE EB | 16 | 20 | 24 |
| ce | A/A，C/C | CE EC CE EC | 16 | 20 | 24 |
| ae | A/A | AE EA AE EA | 12 | 16 | 20 |

- A 为同库全关。B 仅启用重算回压和通信暂存。C 在 B 上加整数分流和就绪等待复用。E 在 C 上另开按需分派。B→E 表示加入整个分流实现，C→E 仅切换 DEMAND，A→E 直接核验整体相对全关的收益。三组各自独立，禁止跨组拼接分母。只对 A→E 考察 10×。
- 每个先验对照分别跑两次稳态和两次分段。稳态通过后，独立分段正反各一次。分段通过后，独立 Level0 正反各一次。表中未计异常重跑。
- 正式前先核对 `sha256sum -c dm.sha256` 并把文件本身的 SHA-256 登记到首次冻结的 `paired_summary_dm.py` 常量 `DM_SHA256`。空值不能启动实测。原 `watch.py` 在实验根独立采样。提前核对守卫、Level2 序列和 4+10 正反序筛选。首批 2+3 审计需包含 va1、va2、vb、vc、ve，直接检查 B→E 与 C→E，确认 E 两卡命中、观察次数下降、访存保护及原计算语义不变。

## 启动

先按方案判断是否启动，以下命令均从原实验根执行。主程序支持 `--stage aa`、`steady`、`phase`、`profile`，自动补齐同一清单的前置区组。每组串行运行。后续确需 ce 或 ae 时替换组名，使用各自新清单。

```bash
python3 -B formal/paired_dm.py be --audit validation_first/ov_audit.json --stage all --dry-run
python3 -B formal/paired_dm.py be --audit validation_first/ov_audit.json --stage all --preflight
python3 -B formal/paired_dm.py be --audit validation_first/ov_audit.json --stage all
```

- 原 `batch_addr.sh` 互斥锁保护整个调度。每腿沿用 `wait_idle.sh`、`launch.sh` 的设备和进程准入，核对原映射及独占，逐 rank 检查 ELF、开关、模型、loss、跳步、输入形状和样本数。无 profiler 正式稳态及独立分段均为 10+50，窗口首尾同步，保留造数。单腿吞吐为 102400 除以慢 rank 同步秒数。
- 同模式先验步时峰谷比减一 ≤2%。正式稳态及分段控制臂步时相对同模式同臂两次先验均值的偏差 ≤2%。每个非 profiler 区组结束后，用各卡 metrics.json 的原始修改时间和同步时长重建采样窗口，两端内缩 5 秒。同卡窗口要求一个工作进程、至少 30 个完整样本。主缺页 ≥50 且读盘 ≥1 MiB 视为干扰。记录采样起止、主缺页、读盘及 D 状态计数。原时间锚点写入区组清单，离线复算不依赖解压时间。
- 发现控制漂移、外部设备进程、宿主干扰、采样缺失，保留并排除整个区组，原序新编号重跑，默认最多重试两次。出现其他校验失败需先查原始记录。STOP 文件阻止新腿。中断续跑沿用原命令，只复用本组已验收区组。
- 正反序各自吞吐倍率的中位数均大于 1，四对至少三对为正，四对中位提升须超过 0.2% 及全部本组稳态先验波动。逐卡独立分段只取后 50 步，分别统计 make_batch 和 H2D。造数缩短在正序、反序和均值三项均不得超过本组同卡先验造数极差的较小值。任何一项超限只作诊断。禁止事后扣减造数。
- 每臂每卡 Level0 两序各第 4–6 步共六步，Free、Stage、Computing 和非重叠通信取步平均。Free 占比按同卡 ΣFree/ΣStage 算，上限 70%。八列表步时用两臂各自平均，末列为 1−优化后占比/优化前占比。
- 早停可返回 0。核对 `paired_be_summary.csv` 的 timing、attribution 和 verdict。健康表为 `paired_be_health.csv`，主机原始采样为 `health.csv`。归档需保留 `paired_be.json`、所有正式 CSV、审计、日志、运行开关和冻结文件，另存原始 trace。

## 独立复算与诊断

从完整轻量归档解包后复算，保留原版脚本和现场注册摘要。离线无需 ELF。

```bash
python -B -X utf8 evidence/formal/paired_summary_dm.py be --root evidence --out replay
python -B -X utf8 evidence/formal/test_dm.py -v
```

如正式稳态通过且分段明确 `input_confounded`，同时尚未尝试任何正式 Level0，可另采独立诊断。仅支持标准组名 be、ce、ae。诊断沿用同一份审计、运行器和原始正式组的配置，独立命名、独立正反序，只保留设备归因，不更改正式结论。

```bash
python3 -B formal/diag_level0_dm.py --group be --preflight
python3 -B formal/diag_level0_dm.py --group be --run
python -B -X utf8 evidence/formal/diag_level0_dm.py --group be --replay --root evidence --out replay_diag
```

独立诊断产生 `diag_be_level0.json`、`diag_be_level0_steps.csv` 和 `diag_be_level0_levels.csv`，不生成正式八列。离线单测使用构造数据，不提供训练性能证据。
