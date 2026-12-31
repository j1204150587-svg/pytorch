# 双卡跨流重算的 MemoryAccess 核验

本目录提供独立采样程序和离线回归。采集目标是检验跨流重算时设备读量是否改变，以及既有读量情景是否仍适用。模型、前后向、优化器、造数、原训练入口和调用次数均沿用 private 组。采样只用于归因，不计入 10+50 正式吞吐或独立 Level0 Free。未执行本目录的实机采样，也没有预填 A/B 数据。

## 遮蔽原因与适用范围

旧 schedule 启动器的 `variant-dmem.sh` 和 `variant-dcache.sh` 先执行 variant-bound.sh，把 overlay 放到 PYTHONPATH 前面。随后 variant-memory.sh 或 variant-cache.sh 又把 meter 放到最前面。Python 启动时自动导入的同名 sitecustomize 只有一个，meter 的版本没有执行 overlay 的 CheckpointSource。两个 rank 的日志均打印了 meter 路径。虽然环境开关打印为 1，ddmem 和 ddcache 的每卡每步 224 个 GroupedMatmul 全在流 47。普通 dd 真的在流 43 执行 56 个重算 GMM，在流 47 执行 168 个。

当前 private 继承的 phase、stream、level2 由 obs/sitecustomize.py 显式执行原 overlay，inspect 由 probe/sitecustomize.py 显式执行原 overlay。普通 profile、steady、audit、short 不启用这两个额外入口。update、clip 的独立探针也有显式串接。核对了 private 实际使用的启动文件摘要或同源归档。这里不对所有历史实验作无条件保证。

当前 runner 的 level2 分支会把 obs 再放到最前，由 observe.py 设置其默认 Level2，不能靠 variant 追加第二个 sitecustomize 来指定 MemoryAccess。本次选用原 runner 的 **probe** 模式，保留原来的 3 步预热、3 步采样和 --profile。原 profile 模式留给 Level0。三个独立 variant 均拒绝其他模式。

[单入口](memlink/sitecustomize.py)在两个 train.py 工作进程中执行[加载逻辑](memlink/ml_front.py)。先逐项验训练源码、checkpoint、原 overlay、设备和开关，再执行原 overlay，最后导入 TorchNPU，仅指定 Level2 和 MemoryAccess。原有 schedule、activities 和输出处理保持不变。退出时读取真实的 sys.modules，核验模块路径、哈希及其运行标记，不为生成证明而主动导入 checkpoint。在 rank 目录独立写入 memlink.json，防止标准输出混行。若入口被遮蔽、模块未导入、调用多次或实际开关不符，本腿不得通过。

## 实机方案

只在新实验根下部署。沿用 private 组相同的 runner、库、overlay、工作负载、锁、亲和性、watch.py 及按新目录配置的 store_profiles_addr.py。允许沿用该组已验证的数值与守卫前提，原五项 00000。所有臂共用 checkpoint `ee8d4c2c…` 及 TorchNPU ELF `d069d22a…`，验证脚本记录完整 SHA-256。将本目录三个 variant 放在实验根，保留 memlink 子目录。新根还需包含 private 的 variant-sca.sh、variant-scb.sh、variant-scp.sh。三份包装均直接 source 对应的原 variant。

|组|顺序|含义|
|---|---|---|
|ab|ml1a、ml1b、ml2b、ml2a|[A 全关](variant-mla.sh)，[B 开 D+R](variant-mlb.sh)|
|bp|mp1b、mp1p、mp2p、mp2b|B 与 [P 增开 PRIVATE](variant-mlp.sh)，只在独立决定验证 PRIVATE 时运行|

在新根的原始环境和守卫核验完毕、watch.py 已启动后，由主调度在实机生成本轮文件清单。下列命令按组单独执行。脚本不会主动启动其他组，不会覆盖同名运行。每腿走原 batch_addr.sh、wait_idle.sh、launch.sh，原 npu-smi 映射、空闲检查、进程采样和设备互斥均保留。

```bash
test ! -e memlink/source.sha256
sha256sum variant-ml{a,b,p}.sh memlink/*.py memlink/sample.sh >memlink/source.sha256
python3 -B memlink/verify_mem.py ab --preflight
bash memlink/sample.sh ab
python3 -B memlink/verify_mem.py ab --check
```

[采集脚本](memlink/sample.sh)单腿结束即执行[核验](memlink/verify_mem.py)，缺证据时停止，保留已跑记录。完成四腿后在 memlink/ab 或 memlink/bp 写出 steps.csv、pairs.csv、inputs.sha256、memlink.sha256。打包原 pack_private.py 时需把 memlink 加入 FOLDERS，并将每个 probe 的 rank*/memlink.json、profiler_info_*.json、step_trace_time.csv、kernel_details.csv、trace_view.json 都保留。该脚本标准的按路径排序打包兼容后续复算。

## 判据

- 每卡核对原三个测量步的样本数、历史 token、候选数，固定种子 1234、每卡 1,024、28 层、32 专家 Top-5、BF16 ZeRO-1。核对模型配置、DeepSpeed 配置、ELF、五项开关、训练完成和未跳步。未重新注入溢出。
- 逐卡检查 profiler_info 的实际等级、ACL_AICORE_MEMORY_ACCESS、3+3 调度及 CPU/NPU 活动。以纳秒开始时刻、流号、任务号、核名和时长逐项匹配 CSV 与 trace。核对设备映射、占用、进程、日志和开关。steps 表记录每腿每卡每步的计算任务数、实际 GMM 和辅助流、暂存核，以及每条传输通路的字节数。不同步之间没有共用平均数作替代。
- A 每卡每步所有 224 个 GMM 在主流。B 与 P 需要 2,688 个重算核，其中 56 个 GMM，主流 168 个 GMM。R 的证据是卡 7 在 ApplyAdamW1、Cast 后、两次清零前恰好多一个长度 1,504,745,640 的 BF16 TensorMove。卡 6 及 A 不应出现该核。P 另需独立流的 28 组 Range 和 ScatterElements。跨臂逐卡逐步比对扣除该暂存核后的核名、类型、形状、格式、数据类型和块数多重集合。此检查不独立证明所有语义、内存地址和 Host 调用次序。
- GM 至 L1、L0C 至 GM、GM 至 UB、UB 至 GM 计数分别乘 1,024 转字节。AI_CPU 的 N/A 按未提供计数处理，不推断其实际流量为零。核表中 1,051 个 BF16 矩阵任务均须有非零 GM 至 L1 计数。分别列重算 GMM 与输入暂存读写。pairs 按顺序和卡列出三步均值及后减前的差值，设备计数含缓存命中和重复搬运，不能据此推断 HBM 字节数。
- [读量情景](memlink/ml_demand.py)核对 896 个矩阵位置、616 个前向向量位置。前者按专家和 QKVO 前向、重算与输入梯度每次乘加 3/128 B，QKVO 权重梯度 3/512 B，注意力两操作数各一次计量。后者按归一化、投影前转置、残差、两次专家投影之间及输出归约的主要读取量计量。每卡步合计条件量分别为 1,838,648,655,872 B、124,017,180,672 B。保留实际小于情景的核数及不足字节数，见 *_below_count 和 *_below_bytes。任一位置出现不足就要修订相应情景，不得丢弃该腿。即使全通过，也不能据此推断物理端口上限或正式 50 步均满足此条件。

## 离线检查与重放

在本地保持各次历史归档目录同级。前两个单测可各自指定合适的解释器。完整实机重放在原 traces.tgz 仍留在 evidence 目录外时使用第三条，摘要从已核验的外部清单取。若完整原文件都已恢复至相应路径，则省略两个 traces 参数。也可用 --leg 单独核验已结束的一腿。

```bash
python -I -B -X utf8 memlink/history.py
python -I -B -X utf8 memlink/test_loader.py
python -I -B -X utf8 memlink/verify_mem.py ab --root evidence --traces traces.tgz --traces-sha256 "${TRACES_SHA256:?}" --check
```

[原始历史样本回放](memlink/history.py)用 Python 3.14.6 标准库复查 54 个卡步结构。ddmem、ddcache 各 6 个卡步误标为 B 均被拒绝，B、P 互换各 12 个卡步均被拒绝。四份独立 rank trace 与核表逐项匹配，另验证了 8 个压缩包成员的读取和校验。仅 12 个卡步有单流 MemoryAccess 数据。跨流切换和 MemoryAccess 同时激活仍须实测。

[启动回归](memlink/test_loader.py)使用 PyTorch 2.10.0+cpu 原始 checkpoint 及原加载器，模拟 TorchNPU profiler 与两个 rank。A、B、P 共六进程均通过，核验重复 profile 调用被拒绝。PRIVATE 的用户开关 INTEGRAL 和 DEMAND 仍关，框架内部按其实现自动设置 _int_enabled 和 _int_demand。三个 shell 包装在 profile、steady、level2、phase、audit、inspect、stream、short 上的 24 种组合均返回拒绝码 45。
