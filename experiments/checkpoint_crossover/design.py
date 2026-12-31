from pathlib import Path
from random import Random
from collections import Counter
import json

def masks(seed):
    rng=Random(seed)
    while True:
        x=[0]*5+[1]*5
        y=[0]*25+[1]*25
        rng.shuffle(x)
        rng.shuffle(y)
        row=x+y
        freq=Counter(zip(row[9:-1],row[10:]))
        if len(freq)==4 and min(freq.values())==12 and max(freq.values())==13:
            return row,[1-v for v in row]
def protocol():
    a,b=masks(1234)
    c,d=masks(1235)
    return dict(p1b=a,p2b=b,p1s=a,p2s=b,c1x=a,c2x=b,c3x=c,c4x=d)
if __name__=='__main__':
    x=(json.dumps(protocol(),indent=1)+'\n').encode()
    p=Path('labels.json')
    if p.exists():assert p.read_bytes()==x
    else:p.write_bytes(x)
