"""Check both plans or audit a finished run with python verify.py results/full."""
import csv,json,sys,zipfile
from pathlib import Path
from plan import schedule

for short,n,total in [(False,21,1090),(True,16,415)]:
    cases,jobs=schedule(short)
    assert sum(map(len,jobs.values()))==n
    assert sum(sum(m.values()) for m in jobs.values())==total
    assert [c for c in cases if 'NoGCR' in jobs[c]]==['C100_IR50']
    print(n,'runs,',total,'epochs')
if len(sys.argv)>1:
    d=Path(sys.argv[1])
    smoke='smoke_only' in d.parts
    assert d.name in ('short','full')
    cases,jobs=schedule(d.name=='short',smoke)
    assert json.loads((d/'plan.json').read_text())==jobs
    with (d/'results.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert [(r['condition'],r['method'],int(r['epochs'])) for r in rows]==[(c,m,e) for c in jobs for m,e in jobs[c].items()]
    for c in jobs:
        for m,e in jobs[c].items():
            p=d/c/m
            assert (p/'done.json').exists() and (p/'best.pt').is_file()
            with (p/'history.csv').open() as f:
                assert [int(r['epoch']) for r in csv.DictReader(f)]==list(range(1,e+1))
    for ext in ('png','pdf'):
        assert len(list(d.rglob('*.'+ext)))==7*len(cases)+2
    if not smoke:
        with zipfile.ZipFile(d.parent/f'CSE752-{d.name}-Complete.zip') as z:
            assert z.testzip() is None and 'REPORT.md' in z.namelist()
    print('Verified',d)
