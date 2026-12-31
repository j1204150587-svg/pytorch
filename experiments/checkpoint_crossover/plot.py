"""Self-contained data view. All inputs have already passed the offline replay."""
from pathlib import Path
import csv
import sys
import statistics as st
def read(name):
    with open(name,encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def scales(y,vmin,vmax):
    return 29+(y-vmin)/(vmax-vmin)*411
def strip(group,target,lo,hi):
    u=group[0]['run']
    col=lambda x:scales(x,lo,hi)
    out=['<svg viewBox="0 0 466 45" role="img" aria-label="每点一个测量步">']
    means=[]
    for j in (0,1):
        ys=13+j*18
        out.append(f'<line x1="29" x2="440" y1="{ys}" y2="{ys}" stroke="#e1e7ed"/>')
        half=[x for x in group if int(x['label'])==j]
        assert len(half)==25
        vals=[float(v[target]) for v in half]
        avg=st.fmean(vals)
        means.append(avg)
        color=('#566886','#99a6bd')[j] if u[0]=='p' else ('#005682','#b14415')[j]
        for i,(r,x) in enumerate(zip(half,vals)):
            dy=(i%5-2)*1.55
            t='B' if r['active']=='0' else 'S'
            out.append(f'<circle cx="{col(x):.2f}" cy="{ys+dy}" r="2.6" fill="{color}" opacity=".57"><title>第 {int(r["step"])+1} 步 · {t} · {x:.3f} ms</title></circle>')
        out.append(f'<line x1="{col(avg):.2f}" x2="{col(avg):.2f}" y1="{ys-7}" y2="{ys+7}" stroke="#151c2c" stroke-width="2.2"><title>平均 {avg:.3f} ms</title></line>')
    out.append('</svg>')
    return ''.join(out),means
rows=[x for x in read('analysis/steps.csv') if x['measured']=='1']
cpu={(p['device'],p['run']):p for p in read('drift/process.csv') if p['span']=='batch'}
def axis(key):
    xs=[float(r[key]) for r in rows]
    return int(min(xs))-2,int(max(xs))+2
body=[]
assert len(rows)==800
lo,hi=axis('batch_ms')
left,right=axis('fb_ms')
for dev in ('6','7'):
    body.append(f'<section><h2>逻辑卡 {dev}</h2><div class="grid head"><span>进程</span><span>造数 · {lo}–{hi} ms</span><span>均值</span><span>前端停顿<br>百万周期</span><span>前向与反向 · {left}–{right} ms</span><span>均值差</span></div>')
    for i,n in enumerate('p1b p2b p1s p2s c1x c2x c3x c4x'.split()):
        if not i:body.append('<div class="note">固定开关 · 上下两行仅为伪标签</div>')
        if i==4:body.append('<div class="note">进程内交叉 · 上行为关闭，下行为开启</div>')
        g=[r for r in rows if r['device']==dev and r['run']==n]
        row=cpu[dev,n]
        assert len(g)==50
        b,m=strip(g,'batch_ms',lo,hi)
        t,z=strip(g,'fb_ms',left,right)
        v=z[0]-z[1]
        body.append(f'<div class="grid"><b>{n}</b>{b}<output>{st.fmean(m):.2f}</output><output>{float(row["front_m"]):.2f}</output>{t}<strong>{v:+.2f}</strong></div>')
    body.append('</section>')
doc='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3 · 鲲鹏 CPU 双卡分段观察</title><style>
body{background:#f4f6f8;color:#182439;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1260px;margin:auto;padding:32px 4vw}h1,h2{letter-spacing:-.02em;line-height:1.25}h1{font-size:30px;margin:6px 0}h2{font-size:20px;margin:4px 0 14px}
small,.note{font-weight:600;color:#315577}.note{font-size:13px;background:#edf4f7;padding:5px 12px}
section{margin:22px auto;background:white;border:1px solid #dce4e8;border-radius:12px;padding:18px;overflow-x:auto}
.grid{display:grid;grid-template-columns:58px 1fr 65px 80px 1fr 64px;align-items:center;gap:6px;border-bottom:1px solid #eef1f4;font:14px/1.35 Consolas,monospace;min-width:820px;text-align:center}
.grid svg{width:100%;display:block}.grid:hover{background:#f7f9fb}.head{color:#536478;font:13px/1.35 "Microsoft YaHei",sans-serif;padding:2px 0 10px}p{max-width:1040px;color:#41516a}a{color:#005682}strong{font-weight:700}
</style><main><small>Qwen3_3B_A0.6B · 训练复现 · 主机分段诊断</small>
<h1>造数随进程变化，前向与反向按开关比较</h1>
<p>同一行中，每个点代表一次测量步，短竖线为该组 25 步均值。悬停查看步号和时间。每列横轴在两张卡上共用，向右表示耗时更长。保留全部 800 个测量卡步。末列是前向加反向的上行均值减下行均值，单位 ms。</p>
<p>p1b、p2b 始终关闭，p1s、p2s 始终开启。c1x 对 c2x、c3x 对 c4x 在相同步号使用互补开关。当前步的开关只在造数、传输和查表结束后切换。前端停顿只测造数期间调用线程的用户态。</p>''' + ''.join(body) + '''
<p>上图仅展示进程内差异。正式结论须结合 <a href="analysis/sensitivity.csv">互补配对及前一步影响</a>、<a href="drift/process.csv">PMU 计数</a> 与 <a href="RESULTS.md">实验记录</a>。不得据此拼算吞吐。</p></main></html>'''
p=Path('timelines.html')
if sys.argv[1:]==['--check']:assert p.read_bytes()==doc.encode()
else:
    assert not p.exists()
    p.write_bytes(doc.encode())
print('PLOT_OK',doc.count('<circle '),len(doc.encode()))
