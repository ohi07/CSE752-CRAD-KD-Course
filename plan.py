def schedule(short=False, smoke=False):
    cases = {'C100_IR1':(100,1),'C100_IR50':(100,50),'C10_IR1':(10,1)}
    if not short:
        cases['C100_IR100']=(100,100)
    jobs={}
    for case in cases:
        methods=['Teacher','CE','Vanilla','CWTM','CRAD']
        if case=='C100_IR50':
            methods.append('NoGCR')
        jobs[case]={m:1 if smoke else (30 if short else 60) if m=='Teacher' else (25 if short else 50) for m in methods}
    return cases,jobs
