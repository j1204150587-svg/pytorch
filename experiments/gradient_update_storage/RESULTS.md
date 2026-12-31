# 回填确实经过队列，未观测到设备复制

**固定复现模型实测。** 卡 6、7 两次独立 2+3 观察和同栈独立 Level2 共同支持保留原顺序。本项仅观测，未改算子、跳过回填或改写 DeepSpeed。没有产生新训练吞吐、Free、数值对照或 x98 结论。

[第一次登记](plan.md) · [修正登记](fixed/plan.md) · [观察器](fixed/probe/sitecustomize.py) · [主机检查](fixed/verify_update.py) · [视图核对](fixed/check.py) · [两版结果](checks.csv)

## 地址与版本

2026-12-31，Qwen3_3B_A0.6B 规模代理，原双卡、原亲和与设备锁，17 张分片表，每卡 1,024，BF16 ZeRO-1、seed 1234。两次均为原始 D+R，五项 00000。进程和牌号映射检查通过。PyTorch 2.10.0+cpu，PTA 2.10.0.post6+git38e483e.hstu5.default1 v4，CANN 9.1.0，DeepSpeed 0.19.3。只在 inspect 时用 Python 3.12 的本地行事件读取元数据。每进程只保存对象代号和存储代号。用弱引用、仍存活的 flat 对象和同次回调的身份判断，未读取张量内容，未插入同步和设备任务。

第一版训练正常退出，观察器只接受整数 dp_world_size，但 engine.py 第 3566 行可产生 2.0。每卡 52 条里 20 条报 TypeError，检查终止，未执行第二次。保留原件。修复只允许该字段也可为浮点数，仍校验值恰为 2 和缩放为 0.5。新目录完整重跑，两轮四个进程共 208 条记录，零采样错误、零跳步。[第一轮](fixed/obs1/update_steps.csv) · [第二轮](fixed/obs2/update_steps.csv)

1. 在 engine.py 第 3492、3495、3500、3503 行，20 个卡步中归约、原位缩放和返回值均指向同一完整 FP32 梯度区间，12,037,965,120 B。缩放前后版本加一。第 3508 行的 buf 与 synced 同存储、同偏移、同长度，前者 TensorImpl 与 flat 相同，后者不同。表中的 copy_same_impl 比较 Python 对象代号，另由[离线重放](replay.py)核对两个 same_impl 字段才确认 TensorImpl 的关系。
2. bf16_optimizer.py 第 176–196 行建立扁平梯度和视图。第 335 行绑定到参数的梯度与本地分区身份一致，长度 6,018,982,560 B，卡 6 相对偏移为 0，卡 7 为 6,018,982,560 B。第 458、460 行 FP32 写回源为本地优化器参数，BF16 目标为独立存储中的本地分区，每卡 3,009,491,280 B。多行调用两次到达第 460 行，不代表两次 AllGather。
3. 上述观测支持全量缩放与更新有数据依赖，回填前至更新前版本还增加 331。不能认定中间无写、版本变化等于设备完成、通过 .data 写必然更新原视图版本或所有历史地址相同。[历史条件估算](https://github.com/j1204150587-svg/pytorch/commit/4f183fdbaab31d66584e378ed03d9312c66a767b)中的 8.649× 仍依赖核时长与整张量假设。

## 同栈 Level2

[24 个卡步](copy.csv) · [按臂与卡分位数](latency.csv) · [解析程序](copy_trace.py) · [原始清单](https://github.com/j1204150587-svg/pytorch/blob/5cac5f8482a8477611e90cf9a21070b7d6780f90/experiments/checkpoint_first_node/refs/traces.sha256)

复用 firstnode 的 db、d2b 作为 D+R 参照，dn、d2n 另列为带入口等待的交叉检查。每组两卡第 4–6 步。没有用两个采样间的地址作匹配。CPU 不含输入形状，由 kernel_details.csv 中长度 3,009,491,280 的 FP32 Mul 锁定唯一锚点。关联设备连接号、CANN、消费线程、correlation_id 和同线程 ranking_backward 内的 aten::mul_、unflatten_dense_tensors、aten::copy_。紧邻后继必须为范数任务。

| 臂 | 卡 | 回填 Host 中位 µs | 入队前中位 µs | 入队中位 µs | 队列中位 ms | 消费中位 µs | ACL 中位 µs | 硬件任务 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 6 |31.940|28.160|1.410|40.305|7.675|3.930|0/6|
| B | 7 |31.305|27.450|1.510|38.363|8.005|3.785|0/6|
| N | 6 |34.605|30.325|1.755|41.972|7.720|3.825|0/6|
| N | 7 |30.920|26.720|1.420|39.306|7.515|3.615|0/6|

db 卡 6 第 4 步，缩放任务 44401、入队 51454，回填入队 51455、ACL 连接号 235127，没有关联的硬件任务。紧邻的设备任务 44402 为范数。该步骤后续同名入队 51458 可追到 4 B 的 SDMA 任务 44404。两臂全部观测均如此。每卡每步共 330 笔此类小复制，设备时长合计 0.192–0.198 ms。回填消费最少也早于缩放完成 227.934 ms，缩放后 0.900–1.461 µs 即开始范数。队列滞留没有阻塞这段设备执行。ACL 计在消费内。未观察到可由通用管理消除的 12 GB 实际复制。

## 复算

本地 Qwen3-MoE-Infra67-update 和 fixed 子目录保留各自 records.tgz、records.sha256。两组摘要固定在 [replay.py](replay.py)。在目录中用 Python 3.12 执行以下命令。脚本只在验证归档摘要和条目后调用其中的核对程序。第二条需同级 Qwen3-MoE-Infra67-firstnode 的 preview.tgz、refs/traces.sha256、l2/ingest.py，或以 --source 指定其目录。

```text
python -B -X utf8 replay.py
python -I -B -X utf8 copy_trace.py --check
```

实际采集在两个全新目录中分别依次使用 setup.sh、collect.sh、close.sh。脚本保留原目录保护与依赖，仓内不含原始大包和运行环境。原始指纹见[首版](records.sha256)和[修正版](fixed/records.sha256)。
