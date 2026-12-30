from pathlib import Path
from statistics import quantiles, median, mean
import csv,sys
if sys.argv[1:] == ['--generate']:
    text=Path('RecordGate.h').read_text()
    body=text[:text.index('        const auto budget = brief();')]+text[text.index('        uint32_t open = 0;'):]
    Path('FutexOnly.h').write_text(body.replace('record_gate','futex_only'))
else:
    rows=list(csv.DictReader(open('wait_raw.csv')))
    assert len(rows)==24024
    values=[]
    for us in (5,20,250,200000):
        for k in 'AB':
            a=[r for r in rows if r['mode']==k and int(r['delay_us'])==us]
            assert all(sum(int(x['block'])==b for x in a)==(3 if us>=1000 else 1000) for b in range(4))
            v=dict(delay_us=us,mode=k,n=len(a))
            for key in ['observed_ns','notify_to_return_ns','cpu_ns']:
                data=[float(r[key])/1000 for r in a]
                v[key[:-3]+'_med_us']=median(data)
                v[key[:-3]+'_p95_us']=quantiles(data,n=100,method='inclusive')[94]
            for j in ('monitor','wake','recheck'):
                v[j]=sum(int(r[j])for r in a)
            values.append(v)
            print(us,k,round(v["notify_to_return_med_us"],3),round(v["notify_to_return_p95_us"],3),round(v["cpu_med_us"],3),v['monitor'],v['wake'],v['recheck'])
    with open('wait_summary.csv','w',newline='') as f:
        w=csv.DictWriter(f,list(values[0]))
        w.writeheader()
        w.writerows(values)
