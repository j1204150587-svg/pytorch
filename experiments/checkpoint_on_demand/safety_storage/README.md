# Checkpoint 私有存储登记修复

[补丁](storage.patch) 仅针对 PyTorch 非重入 checkpoint 的 `_IntBranch`。用 [prepare.py](../prepare.py) 重建的实测版 checkpoint_demand.py 保持原样，SHA-256 为 `7a8bbf37f0f51064cebdfb4b1006f849817016dc398b539e67b1b97ff4e3f13a`。[独立生成的修补版](build_storage.py) 的 SHA-256 为 `ae1c4adb9ddb9fbab52660d99ff5b58f955d9a8d33043ee1319a0b1970e5bc64`。旧版训练性能数据仅适用于旧哈希。

2026-12-30 在 88 主机卡 6、7 实测。C 和 E 两种开关下，双 rank 均完成独立守卫检查，四个 rank 结果均为 STORAGE_GUARD_OK。两次运行分别查到与 torchrun 一致的两个设备进程，无其他设备进程。仅验证保护逻辑，未以修补版重新训练。GitHub 只附补丁、用例和汇总，完整日志、运行器与设备采样在本机证据目录。

## 复现与修复

```python
def forward(x):
    x.sort()               # 首次保存整数，触发按需分支
    order = x.argsort()    # 主流生产
    q = order // 2         # 辅助流分配
    u = q.view(-1)         # u = q.detach() 也可复现
    u.data = order         # 更换别名的底层存储
    return x.index_select(0, q)
```

旧版 `private` 的键是最初的 StorageImpl 地址，值可能随后被同布局别名替换。别名经 `.data` 换绑后，`join()` 对主流调用 `record_stream` 时，登记的是 `order`，漏掉了主流随后读取的 `q`。等待事件保证数据就绪，单独等待事件无法保证主流使用期间内存不被回收。CPU 复现只观测到登记目标错误，未观测到设备数据损坏。

修补版为每份新私有分配调用一次 `out.detach()`，通过另一个不对调用方暴露的 TensorImpl 持有原存储，汇合时依次登记后释放。普通原地写和同布局别名均复用已有存储记录，原 `private` 保留布局、版本判定职责。此处分开保存有实际原因，在 CPU PyTorch 2.10 的 dispatch 回调内构造的 detach 可能不共享版本计数器。若只把 `private` 的值换成 detach，原地写后再次写入会提前触发汇合。构造失败时先同步辅助流再抛出。

适用范围沿用原有单线程、默认流、已审计纯前向限制。这里只守住私有分配在别名换绑时的登记目标。直接越过 dispatcher 的数据写入、主流来源张量换绑引发的就绪记录失效、原始指针访问、并发写入均未纳入保护。新增的 TensorImpl 和列表维护有主机开销，尚需单独评估。

## CPU 回归

从本实验根目录执行，需 PyTorch 2.10 且可导入 [dev/cpu_demand.py](../dev/cpu_demand.py)。

```bash
python -B safety_storage/build_storage.py
python -B safety_storage/cpu_storage.py
```

[CPU 原始日志](cpu_result.log) 使用 Python 3.12.15、PyTorch 2.10.0+cpu。保留真实 dispatcher、非重入 checkpoint、重算及反向，仅替换设备入口和流接口。以 StorageImpl 地址分类，`origin`、`side` 表示实际登记对象。旧版预期错误标为 `EXPECTED_FAILURE`。

| 用例 | 旧版主流登记 | 修补版主流登记 |
|---|---|---|
| view、detach、原对象换绑 | order | q |
| 两份私有存储换绑 | order、order | q、z |
| 同一对象连续两次写入 | q | q |
| 保留异常回溯 | order | q |

按需分流开与关分别检查上述六例，旧版共复现 10 例错登记，修补版 12 例通过。正常返回用例的输出、输入梯度与 eager 逐元素一致。新旧版计数和模拟流调用顺序一致。重用开与关的 scatter 检查、原有守卫以及额外的构造失败注入均通过。日志末尾为 `CPU_STORAGE_OK`。

## 双卡独立测试

[生成器](build_runner.py) 从原实验的 `dm.sha256` 所指定文件派生脚本。若本地没有原启动文件，使用同哈希的 overlap/evidence 副本。目录内已经生成脚本，可直接上传整个 `safety_storage` 目录至原 demand runner 根。修改过脚本模板或生成器时，可在原根通过 `python3 -B safety_storage/build_runner.py` 重建。

```bash
bash safety_storage/check.sh > safety_storage/check.out 2>&1
```

入口先核对映射和占用，沿用设备锁、容器、绑核及 torchrun 双进程。仅测试修补版，先 C 后 E，两组分别关闭、开启按需分流，保留整数分流与就绪复用。每 rank 都独立执行 [存储检查](storage_cases.py) 与原有 [demand 守卫](../dev/demand_cases.py)。NPU 的 `record_stream` 保留实际调用。每组校验 `STORAGE_GUARD_OK` 的 rank 与模式、退出状态及设备采样，两组完成后输出 `STORAGE_TWO_RANK_OK`。入口本身不训练模型，也不产生端到端计时。

`storagec` 和 `storagee` 的日志、退出状态与设备采样都写在本目录。重跑用新的前缀，例如 `bash safety_storage/check.sh retry1`。
