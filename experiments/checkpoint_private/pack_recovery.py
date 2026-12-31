"""Validate an exact, previously excluded diagnostic failure. Preserve pack_report unchanged."""
import hashlib
import json
from pathlib import Path

def require(ok, *msg):
    if not ok:
        raise ValueError(*msg)

def verify(root, report):
    failed = 'diag_p1_bp_1_1_b'
    marker = (root/failed/'exclude.json').read_bytes()
    require(hashlib.sha256(marker).hexdigest() ==
            '161786b246d72ba4257199d13d2fb09835a80ee250836684760c17f41e9a9423', 'excluded marker')
    plan = json.loads((root/'diag_bp_level0.json').read_bytes())
    require(plan['binding']['group']=='bp' and plan['attempts'][0] == json.loads(marker), 'profile failure')
    runs = report['runs']
    require(report['incomplete'] == [failed] and len(runs)==48, 'unregistered incomplete data')
    entry = runs[failed]
    require(entry['status']=='0' and entry['excluded'] and entry['mode']=='profile'
            and entry['missing']==[failed+'/rank000/.../step_trace_time.csv'], 'wrong failure')
    require('diag_p1_bp_1_2_p' not in runs, 'unexpected second leg')
    require(all(x['status']=='0' and not x['missing'] for n,x in runs.items() if n!=failed), 'other loss')
    accepted = set()
    for k,trial,order in [('profile1',2,'bp'), ('profile2',1,'pb')]:
        a = plan['blocks'][k]
        require(a['trial']==trial and a['order']==order and a['status']=='accepted', 'unexpected trial')
        for n in a['names']:
            require(n!=failed and n not in accepted and runs[n]['mode']=='profile'
                    and not runs[n]['excluded'], 'invalid selected diagnostic')
            accepted.add(n)
    require(len(accepted)==4 and len(plan['attempts'])==3, 'missing diagnostic')
    print('Verified four complete diagnostic runs. Retained incomplete and excluded', failed, flush=True)

if __name__=='__main__':
    import pack_private
    require(hashlib.sha256(Path('pack_private.py').read_bytes()).hexdigest()==
            'f60d20dac1c9c22acbcceae21067a43b3f25c11872478b1c43e02905206b0193','packer hash')
    verify(Path('.'),pack_private.inventory(*pack_private.select()))
    pack_private.main()
