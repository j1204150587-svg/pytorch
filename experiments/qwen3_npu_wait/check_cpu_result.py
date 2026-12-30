"""Only the D -> G increment. Pass a directory containing the measured CSVs."""
import csv
import sys
from pathlib import Path
from statistics import mean, median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('measurements')

def read(name):
    with (root / (name + '.csv')).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

windows = read('sync_windows')
parts = {(r['run'], r['device']): r for r in read('event_short')}
stats = {}
for mode in 'ab':
    selected = [r for r in windows if r['run'] in ('ep1' + mode, 'ep2' + mode)]
    assert len(selected) == 4
    assert {(r['run'], r['device']) for r in selected} == {
        ('ep' + i + mode, d) for i in '12' for d in '67'}
    for row in selected:
        item = parts[row['run'], row['device']]
        assert float(row['waits']) == float(item['waits']) == 27
        for clock in ('cpu', 'wall'):
            total = sum(float(item[k + '_' + clock + '_ms']) for k in ('pre', 'acl', 'post'))
            assert abs(total - float(row['full_' + clock + '_ms'])) < 1e-6
    stats[mode] = mean(float(r['full_cpu_ms']) for r in selected)
print("Caller CPU ms per step", stats, "reduction %", 100*(1-stats['b']/stats['a']))
pairs = [r for r in read('paired_evt_warm_pairs') if r['pair'] == 'd->g']
assert [r['block'] for r in pairs] == list('1234')
speed = median(float(r['a_ms']) / float(r['b_ms']) for r in pairs)
print("Steady paired median throughput change %", 100*(speed-1))
s, = [r for r in read('paired_evt_warm_summary') if r['pair'] == 'd->g']
assert abs(speed - float(s['speed'])) < 1e-10
assert s['timing'] == s['attribution'] == 'False'
for v in read('paired_evt_warm_levels'):
    assert int(v['steps']) == 6
    assert abs(float(v['free_pct']) - 100*float(v['free_ms'])/float(v['stage_ms'])) < 1e-9
