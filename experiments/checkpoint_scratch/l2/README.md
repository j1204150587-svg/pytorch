# 前向临时写入的独立复算

[输入来源、统计与观察边界](../SCREEN.md) · [分析入口](analyze.py) · [采集](../sample.sh) · [计算与事件核对](replay/summary.json) · [原版边界与修补](../safety/README.md)

使用 Python 3.11 或更新版本，在工作目录放置原始 preview.tgz 和 refs/traces.sha256，并以采集输出中的独立 SHA-256 核对。原始大包只保存在实验工作区。

```bash
python -B -X utf8 l2/analyze.py --manifest-sha256 78e9222dbdc8091677402881069213dc45f871f331f67a93d52b16c41ac38fe6 --archive-sha256 dda78afb9d254d3a5bab86c284a0438808d121211b227745bef9f904b737fedc --out review_l2
python -B -X utf8 l2/aten.py --check
```

第一条重建原始结果，和同版 replay/results.sha256 比较。第二条单独检查 ATen 记录。完整结果目录包含逐帧原数，GitHub 只选取小表及原始清单，无法只靠 GitHub 重放大 trace。
