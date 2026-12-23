"""Build a compact archive using completed conditions only."""
import csv, json, zipfile
from pathlib import Path

def package(out):
    plan=json.loads((out/'plan.json').read_text())
    ready=[c for c in plan if all((out/c/m/'done.json').exists() for m in plan[c])]
    if not ready:
        print('No complete conditions yet.')
        return
    with (out/'results.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert [(r['condition'],r['method']) for r in rows]==[(c,m) for c in ready for m in plan[c]]
    for r in rows:
        assert int(r['epochs'])==plan[r['condition']][r['method']]
    status='Complete' if len(ready)==len(plan) else 'Partial'
    lines=['# CSE752 | Reliability-aware knowledge distillation','',
           f'{status} study with {len(ready)} of {len(plan)} conditions evaluated.',
           '', 'Does CRAD-KD improve MobileNetV2 accuracy and calibration when the training distribution becomes long-tailed?',
           '', 'Each condition uses a separate ResNet-34 teacher. We reserve 5,000 stratified validation images before subsampling the training set. Validation accuracy selects checkpoints every five epochs. Teacher temperature is fitted on validation logits. The official test set measures generalization.',
           '', '## Test results','', '| Condition | Model | Top-1 (%) | Macro F1 (%) | ECE (%) | NLL |',
           '|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append('| '+' | '.join([r['condition'],r['method']]+[f'{float(r[k]):.3f}' for k in ('top1','macro_F1','ECE','NLL')])+' |')
    lines+=['','## Paired comparisons','','Positive accuracy differences favor CRAD-KD. Negative ECE differences favor CRAD-KD. All differences are in percentage points.','']
    for c in ready:
        by={r['method']:r for r in rows if r['condition']==c}
        for m in ('CE','Vanilla','CWTM','NoGCR'):
            if m not in by: continue
            keys=['top1','macro_F1','ECE']+(['few'] if by[m]['few'] else [])
            delta=', '.join(f'{k} {float(by["CRAD"][k])-float(by[m][k]):+.2f}' for k in keys)
            lines.append(f'- {c}, CRAD minus {m} gives {delta}.')
    lines+=['','Few-shot recall averages classes with fewer than 20 training images. NoGCR removes gradient projection from the selected layers at IR50. The single seed (42) cannot establish statistical significance. Gaussian noise tests cover only one corruption family.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    target=out.parent/f'CSE752-{out.name}-{status}.zip'
    with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            rel=p.relative_to(out)
            if len(rel.parts)>1 and rel.parts[0] not in ready+['figures']: continue
            if p.suffix in {'.csv','.json','.md','.tex','.pdf','.png','.npz'}:
                z.write(p,rel.as_posix())
    target.with_suffix('.tmp').replace(target)
    print('Evidence archive',target)
