"""Run the same attribution on the two variants of the isolated gate ELF."""
from pathlib import Path
text=Path('event_probe/report.py').read_text()
assert text.count('^variant eventprobe 00000')==1
exec(compile(text.replace('^variant eventprobe 00000','^variant (?:offprobe|onprobe) 00000'),'event_report.py','exec'))
