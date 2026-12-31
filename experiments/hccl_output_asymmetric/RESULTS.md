# 两端分别判断能否暂存输出的风险

**四组回退实测均比 R 慢 22.02–22.05 ms。** 在调用者输入、原输出、通信载荷和接收区本地槽都按原设计保护时，只在第二端获得临时输出会超过预设的 3 ms 容限。独立准入方案淘汰，未接入训练。既有 D+R 组合不变。

## 2026-12-31 双卡隔离传输实测

[上机前方案](probe/README.md) · [每组结果](blocks.csv) · [判定](decision.json) · [卡 6](evidence/slot1/time0.csv) · [卡 7](evidence/slot1/time1.csv)

卡 6、7 使用同一台主机、训练容器、独立传输 runner、亲和、2.10 五项同库全关和 HCCL HOST。无模型、DeepSpeed 或 profiler。两臂在卡 7 先暂存 3,009,491,280 B 对齐输入，再做一次原始 AllGather。P1 只在卡 7 增加独立的临时输出和远端片回搬。卡 6 始终收在原址。每笔在设备同步和卡间屏障之后计时，包含实际申请、前置复制、通信、回搬和末尾设备同步。

| 顺序 | 同组 R 中位 ms | P1 中位 ms | P1 多用 ms |
|---|---:|---:|---:|
| R → P1 |72.379649|94.432139|22.052490|
| P1 → R |72.370239|94.415008|22.044769|
| R → P1 |72.403510|94.429739|22.026229|
| P1 → R |72.392919|94.411388|22.018469|

每卡 56 笔，含 16 笔预热。每组取测量的 5 笔、每笔先选两卡较慢端。R 四组极差 0.033271 ms。卡 7 额外分配峰值 R 为 3,009,491,456 B，P1 为 9,028,474,368 B。两端逐笔内容、存储和视图核验通过。P1 的 Python 回搬会使版本计数多 1，不能用于训练部署。设备采样仅见两个受控进程，结束后两卡空闲。

## 尝试无优化路径

- [既有合槽](https://github.com/j1204150587-svg/pytorch/blob/b7c53718ff9fd713c94b7217c6c949f71638d9aa/experiments/hccl_output_slot/RESULTS.md)只测了 F1 的共享发收槽。[旧扫描](https://github.com/j1204150587-svg/pytorch/blob/3a891ca1db6996151f5c7e9220d331b2b5b7f759/experiments/hccl_output_capacity/fallback/README.md)只含全量回搬或不回搬。本次用 P1 补齐独立发送且只搬远端的首次同口径检查。模拟的是一端准入后的传输，未注入分配失败。无法据此分摊各条 DMA 的耗时，也不能外推为实际每步都发生 22 ms 回退。
- [112 份训练快照复算](fragment/README.md)显示，卡 7 当前流有约 11.8 GB 完整闲置段。最大段留给输出后，输入至少需要合计 12 个独立段才够用。普通池不能将这些段直接拼成一个连续地址。即使将来解决连续空间问题，单端准入仍存在本轮实测风险。不清缓存、不增加双端协商、不提前覆盖调用方原输出。

## 核验

在此目录用 Python 3.11+ 原样复核两张 CSV，包含预热。审核脚本不连接设备。

```bash
python -B -X utf8 -c "import csv,sys,json,pathlib,hashlib;sys.path.insert(0,'probe');import review;p=pathlib.Path('evidence/slot1');r=json.load(open('decision.json'));f=[p/('time%d.csv'%i) for i in (0,1)];assert all(hashlib.sha256(x.read_bytes()).hexdigest()==r['inputs'][x.name] for x in f);d=review.summarize([list(csv.DictReader(x.open())) for x in f]);assert all(d[k]==v for k,v in r.items() if k!='inputs');print(d['fallback_savings_ms'])"
```

本地保存完整 results.tgz、启动清单和日志。[复算器](replay.py)校验原包、33 件及每笔结果，并重新运行守卫和分组检查。已执行下列命令。原包和机器路径不上传。

```bash
python -I -B -X utf8 replay.py --sha256 33a138bc74362dc6d995d100ffd1efe5421727f6a4e30ec2549429da1b064145 --check
```
