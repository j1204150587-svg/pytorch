# Qwen3 双卡阶段结论与 PREFIX 短测

**截至 2026 年 12 月 31 日收尾，保留 PyTorch 非重入 checkpoint 跨流重算与回压 D、PTA HCCL 只读输入对齐暂存 R。相对同库全关的独立四对吞吐倍率中位数为 1.08873×，未达 10×。** 没有新增确认的鲲鹏专属提速，也没有 x98 同条件数据。此次按用户要求结束实验，卡 6、7 退出时无设备进程。原安装和工作负载未更换。

## 有实测收益的优化

[正式组合及单开记录](https://github.com/j1204150587-svg/pytorch/blob/6d8997b10cd091a9d7b1e16c5ac60b170aec152b/experiments/hccl_input_staging/RESULTS.md)采用固定 Qwen3_3B_A0.6B 规模复现，从 Qwen3-0.6B 初始化，17 张分片侧表、28 层、32 专家 Top-5、双 rank 每卡 1,024、BF16 ZeRO-1、seed 1234。PyTorch 2.10.0+cpu、TorchNPU 2.10.0.post6+git38e483e.hstu5.default1 重编 v4、DeepSpeed 0.19.3、CANN 9.1.0。原五项 00000，保留相同模型、原 runner、造数、亲和和通信。结论仅适用于固定复现模型。

[PyTorch D](https://github.com/j1204150587-svg/Focus/tree/873bca3af778ef0aa2659fe1056825764a0590b8/qw) 在 torch/utils/checkpoint.py 保存输入就绪事件，首个保存值取回时将重算交给辅助流，限制在途量并在消费前汇合。[PTA R](https://github.com/j1204150587-svg/pytorch/blob/ea785351a5f43f4da91b9eb6425f4e2a56089ed2/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp) 在 ProcessGroupHCCL::stageReadOnlyInput 对满足条件的大块未对齐只读输入进行暂存。这次只在卡 7 的更新 AllGather 命中，每步一次。原库 D 单开复验 +7.934%，重编同库 R 单开 +0.644%，在 D 上加 R 的独立增量 +0.904%。不同对照的收益不可相加。

下表仅回列此前同栈全关到 D+R 直比。无 profiler 预热 10 步，首尾同步测 50 步，含造数。均值节省 339.035 ms/步，493.779 → 537.735 样本/秒，四对吞吐分别增加 8.6431%、8.8002%、8.9459%、9.2195%。第一行卡 6，第二行卡 7。前三列使用平均步时及其相对降幅。另做两序独立 Level0，均取第 4–6 步。占比按同卡 ΣFree / ΣStage，末列为占比相对降幅。

|优化前端到端|优化后端到端|端到端提升比例|优化前 Free|优化前 Free 占比|优化后 Free|优化后 Free 占比|Free 占比提升比例|
|---:|---:|---:|---:|---:|---:|---:|---:|
|4147.610 ms/步|3808.575 ms/步|8.1742%|64.050 ms/步|1.57992%|61.929 ms/步|1.66955%|−5.6727%|
|4147.610 ms/步|3808.575 ms/步|8.1742%|65.037 ms/步|1.60531%|65.478 ms/步|1.76527%|−9.9647%|

两卡 Free 分别变化 −2.121、+0.441 ms/步，全关也满足 70% 上限。主要变化在 Computing，各减少 307.404 和 301.772 ms/步，未重叠通信减少 35.145 和 40.796 ms/步。未证实同流相同物理提交次数时每笔 ACL 提速。

## PREFIX 本轮只完成初筛

[实现 57765d43](https://github.com/j1204150587-svg/pytorch/commit/57765d431959b2c85040685f7f692ed1a9c1a1ff) · [设备归因 2e05c847](https://github.com/j1204150587-svg/pytorch/commit/2e05c847dcc682ef973fea542407ba7395f83dab) · [冻结正式协议 ec47325a](https://github.com/j1204150587-svg/pytorch/commit/ec47325ad560b70c7edfd27f816e5c9eb86e5d1b)。B 开 D+R，F 仅新增 TORCH_NPU_CKPT_PREFIX=1。两臂关闭 PRIVATE。原前向在多结果调用前记录依赖，独立临时分配与私有写入走辅助流，首次冲突前汇合。[改动与守卫](DEVELOPMENT.md) · [调用与提交](DISPATCH.md)

[三次 2+3 审计](hits.csv)两卡都通过。F 首步有额外路由检查，每卡 28 帧各只有一次工厂操作，后四步各 112 帧完整执行。每卡合计 252 次工厂、112 次写入、140 次汇合。各组 loss、logits、抽样更新和优化器状态无测得差异，抽样梯度最大相对 L2 为 7.265×10⁻¹⁰，侧表整体哈希在 B 自比也不一致。未跳步，未注入溢出。[数值](numeric.csv)

[独立双序 Level2](l2/replay/pairs.csv)中，F 共 336 个采样帧全部发生预期重叠。前窗缩短 21.757–21.954 ms/步，尾窗变慢 3.921–5.277 ms/步，整步核并集缩短 13.033–18.455 ms/步。每步 112 个计算核换流，多 168 个记录和 56 个等待。每笔散写的消费服务结束至少比设备开始早 4.242 ms。

|无 profiler 4+10 短测|B ms/步|F ms/步|B 样本/秒|F 样本/秒|吞吐变化|
|---|---:|---:|---:|---:|---:|
|BF|3822.189|3797.762|535.819|539.265|+0.6432%|
|FB|3820.555|3808.265|536.048|537.778|+0.3227%|

[短测原数](rescreen/selected.csv) · [主机窗口](rescreen/windows.csv)。[10+50 自比](partial/paired_bf_legs.csv)只完成 A/A 的 4136.952、4143.552 和 B/B 的 3813.305、3798.830 ms/步，波动分别为 0.15954% 和 0.38104%。A 为全关。这四次都未开启 PREFIX。随后首个分段自比只跑完第一腿，按用户收尾指令在下一腿之前 STOP，[整对排除](partial/paired_bf_excluded.csv)。没有正式 BF 对照、造数归因或 PREFIX Level0，不计入交付。[复算](复算.md) · [尝试无优化路径](尝试无优化路径.md)
