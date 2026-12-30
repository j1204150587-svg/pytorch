"""Derive an alternate loader for health-qualified screen file names only."""
import difflib
import hashlib
from pathlib import Path
F=Path('formal')
R=Path('rescreen')
assert hashlib.sha256((F/'formal.sha256').read_bytes()).hexdigest()=='5b9415dde6944ae3c29d7dd6d834d486bbc99a3d3149cbfcdec67e37e1f92e21'
diffs=[]
for line in (F/'formal.sha256').read_text().splitlines():
    h,name=line.split('  ')
    p=Path(name)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    if name.endswith('.md'):continue
    s=initial=p.read_text(encoding='utf8')
    s=s.replace('formal/', 'rescreen/').replace('insert(0,"formal")','insert(0,"rescreen")')
    if p.name=='paired_summary_sc.py':
        s=s.replace('with (root/"short_scratch.csv").open','with (root/"rescreen/selected.csv").open')
        s=s.replace('        b, s = (100*max(load(root/f"s{i}{k}"','''        prefix=row["prefix"]
        check(prefix in [p+str(i) for p in "stu"] and row["accepted"]=="1","short selection")
        b, s = (100*max(load(root/f"{prefix}{k}"''')
        s=s.replace('    for n in ("s1b", "s1s", "s2s", "s2b"):', '''    extra.update(("rescreen/input.sha256","rescreen/clean.py","formal/formal.sha256","formal/plan.md",
                  "rescreen/attempts.csv","rescreen/selected.csv","rescreen/windows.csv","rescreen/times.json"))
    for n in {k.rsplit("-",1)[0] for k in load(root/"rescreen/times.json")}:
        check(re.fullmatch("[stu][12][bs]",n),n)
        extra.update(n+suffix for suffix in (".devices",".exit",".log"))''')
    if p.name=='test_sc.py':
        s=s.replace('        write_csv(Path("short_scratch.csv"),[dict(order=o,b_ms=', '        Path("rescreen").mkdir(exist_ok=True)\n        write_csv(Path("rescreen/selected.csv"),[dict(order=o,prefix="s1" if o=="BS" else "s2",accepted=1,b_ms=')
    if p.suffix=='.py':compile(s,p.name,'exec')
    target=R/p.name
    assert not target.exists() or target.read_bytes() in (s.encode(),initial.encode())
    if not target.exists() or target.read_bytes()!=s.encode():target.write_bytes(s.encode())
    diffs.extend(difflib.unified_diff(initial.splitlines(True),s.splitlines(True),'a/'+name,'b/'+target.as_posix()))
(R/'loader.patch').write_bytes(''.join(diffs).encode())
