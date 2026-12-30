# 通信暂存的附加守卫

此目录存放实验实现的增量补丁。应用目标为 [ea785351](https://github.com/j1204150587-svg/pytorch/commit/ea785351a5f43f4da91b9eb6425f4e2a56089ed2) 或同一份 ProcessGroupHCCL.cpp。保留外层目录的正式实测版本。[训练计时](../RESULTS.md)只对应应用附加守卫前的版本。

* 原生缓存分配器、Storage 分配器身份、数据与上下文地址都要匹配。关闭缓存或使用外部分配器时回到原路径。仅检查原始 deleter 不足以判断能否安全地调用快照与跨流登记。
* 确保没有格式转换生成的临时输入或输出。AllGather 还要满足分区数与进程组大小相同。开启静默检查或设置 NSLB_CP 时回退。
* 未改变暂存、事件、内存生命周期或 HCCL 流程。显存快照仍存在并发竞态，仍默认关闭。

从代码库根目录执行。应用补丁后使用与实验环境相同的 2.10 构建方法重编，先检查安装包路径和实际 SHA-256。测试需独占映射好的两张 NPU，沿用原实验的设备准入和锁。勿将实验库安装到共用环境。

```bash
git apply --check experiments/hccl_input_staging/hardened/v4_to_v5.patch
git apply experiments/hccl_input_staging/hardened/v4_to_v5.patch
sha256sum torch_npu/csrc/distributed/ProcessGroupHCCL.cpp
```

加固后的文件摘要为 3fb3379814d45351bb95d5ea3820f667f3104095e94cdb010564af6cd65860c7。实机重编的 ELF 为 d67c30f21a238f71dce8bc27afa6ebed7e66d9e1cde6db06669172f1b11ff787。以下命令在全新测试目录中执行。放入本目录的两个 Python 脚本，提前将 EXPECTED_ELF 设为当前测试库的 SHA-256。测试脚本删除了对原机私有包目录的依赖，检查每个进程实际载入的库。

```bash
set -eu
: "${EXPECTED_ELF:?set the SHA-256 of the tested libtorch_npu.so}"
export EXPECTED_ELF TORCH_DEVICE_BACKEND_AUTOLOAD=0 HCCL_OP_EXPANSION_MODE=HOST
export TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 MULTI_STREAM_MEMORY_REUSE=1
export TORCH_NPU_HCCL_STAGE_AUDIT=1
for group in gm gx; do
    extra=()
    if [[ "$group" == gx ]]; then extra=(--extra); fi
    for i in 0 1; do
        name=$group$i
        test ! -e "$name" && test ! -e "$name.log" || exit 2
        export TORCH_NPU_HCCL_STAGE_INPUT="$i"
        rc=0
        python3 -B -m torch.distributed.run --standalone --nproc-per-node=2 smoke_hard.py "$name" "${extra[@]}" >"$name.log" 2>&1 || rc=$?
        echo "$rc" >"$name.exit"
        test "$rc" = 0
    done
done
python3 -B check_hard.py
```

双卡独立实测通过。每卡原十组用例，关闭与开启时两卡合计命中 0 和 13 次。新增每卡五组，包含不等分 AllToAllV、跨流准备和等待、同存储不同切片、输出偏移及梯度记录。后面三组均回退，两卡共命中 0 和 4 次。原生缓存分配的这些结果不能代替自定义分配器、极端显存压力、异常注入或长时训练验证。

补充实验中，首次 gx0 设备采样漏掉一个工作进程。随后两臂一起重跑，检查完成后保留上下文 6 秒便于采样，两个进程均采到且无额外进程。另做了同一加固库上的五次 2+3 训练审计。单开和组合在两卡各命中 0 和 5 次。两卡 loss、完整 logits 和抽样更新与对照一致，梯度、侧表优化器抽样相对 L2 最大分别约 1.625×10⁻⁹、2.839×10⁻⁹。没有注入溢出。侧表全量更新哈希在全关自比中也有差异。没有将加固版本的审计时间计入性能对照。
