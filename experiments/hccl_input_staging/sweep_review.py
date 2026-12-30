from pathlib import Path
import statistics as st,csv,sys
for i in (0,1):
    ts={}
    for r in (0,1):
        for row in csv.DictReader(open(Path('window'+str(i))/f'r{r}.csv')):
            k=tuple(row[k] for k in ['api','mb','off','order','step'])
            ts[k]=max(ts.get(k,0),int(row['ns'])/1e6)
    if i==0:a=ts
    else:b=ts
assert len(a)==len(b)==252 and set(a)==set(b)
with open('sweep_compare.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('api mb off a_ms b_ms reduction_pct forward_pct reverse_pct'.split())
    for k in sorted({t[:3] for t in a},key=lambda t:(t[0],int(t[1]),int(t[2]))):
        def run(m,o=None):return st.median([v for t,v in m.items() if t[:3]==k and (o is None or t[3]==str(o))])
        row=[*k,run(a),run(b),*[(1-run(b,o)/run(a,o))*100 for o in (None,0,1)]]
        w.writerow(row)
        print(*k,*[round(x,3) for x in row[3:]])
