"""Fresh CSE752 benchmark. All paths are relative to the extracted package."""
import argparse, csv, gc, json, math, os, sys, time, uuid, platform
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import torchvision
from src.models import build_model
from src.losses import CRADKDLoss, BaselineDistillationLoss
from src.optim import backward_with_gcr
from src.calibration import compute_class_competence, TemperatureScaler

ROOT = Path(__file__).resolve().parent
from plan import schedule
STATS = {10:([.4914,.4822,.4465],[.247,.2435,.2616]),
         100:([.5071,.4867,.4408],[.2675,.2565,.2761])}
SEED = 42

def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def save(path, obj):
    tmp = path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)

def read(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def table(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def dataset(k,ir,d,smoke):
    rng = np.random.default_rng(SEED)
    if smoke:
        x = rng.integers(0,256,(k*3,32,32,3),dtype=np.uint8)
        y = np.tile(np.arange(k),3)
        xt,yt,names = x[:k].copy(),y[:k].copy(),list(map(str,range(k)))
    else:
        cls = torchvision.datasets.CIFAR10 if k==10 else torchvision.datasets.CIFAR100
        train = cls(str(ROOT/'data'),train=True,download=True)
        test = cls(str(ROOT/'data'),train=False,download=False)
        x,y,xt,yt,names = train.data,np.array(train.targets),test.data,np.array(test.targets),train.classes
    tr,va = [],[]
    for c in range(k):
        ix = rng.permutation(np.flatnonzero(y==c))
        n = 1 if smoke else 5000//k
        count = max(1,round((len(ix)-n)*ir**(-c/(k-1))))
        va.extend(ix[:n])
        tr.extend(ix[n:n+count])
    tr,va = np.array(tr),np.array(va)
    counts = np.bincount(y[tr],minlength=k)
    assert not np.intersect1d(tr,va).size and counts.min()>0
    if not smoke:
        assert len(va)==5000 and len(yt)==10000 and (ir!=1 or len(tr)==45000)
    np.savez(d/'split.npz',train=tr,validation=va)
    samples = np.array([x[tr[np.flatnonzero(y[tr]==c)[0]]] for c in range(k)])
    hist = np.stack([np.bincount(x[tr,:,:,i].ravel(),minlength=256) for i in range(3)])
    np.savez(d/'eda.npz',samples=samples,hist=hist,names=names,counts=counts)
    table(d/'classes.csv',[dict(id=c,name=names[c],train=counts[c],validation=sum(y[va]==c),
          test=sum(yt==c)) for c in range(k)])
    return [(torch.from_numpy(a).to(DEV),torch.from_numpy(b).long().to(DEV))
            for a,b in [(x[tr],y[tr]),(x[va],y[va]),(xt,yt)]]

def batches(data,k,b,epoch=0,noise=0):
    x,y = data
    n = len(y)
    rng = torch.Generator().manual_seed(SEED+epoch)
    perm = torch.randperm(n,generator=rng).to(DEV) if epoch else torch.arange(n,device=DEV)
    mean,std = [torch.tensor(a,device=DEV) for a in STATS[k]]
    if epoch:
        shift = torch.randint(0,9,(2,n,1,1),generator=rng).to(DEV)
        flip = (torch.rand((n,1,1),generator=rng)<.5).to(DEV)
        j = torch.arange(32,device=DEV)
        scan = torch.arange(b,device=DEV)[:,None,None]
    if noise:
        gen = torch.Generator(device=DEV).manual_seed(SEED)
    for i in range(0,n,b):
        ids = perm[i:i+b]
        a = x[ids]
        if epoch:
            # Zero-pad by four on each side. Same per-image views across all methods.
            a = F.pad(a,(0,0,4,4,4,4))
            rows = shift[0,i:i+b]+j[:,None]
            cols = shift[1,i:i+b]+torch.where(flip[i:i+b],31-j,j)
            a = a[scan[:len(ids)],rows,cols]
        a = a.float()/255.
        if noise:
            a = (a+noise*torch.randn(a.shape,device=DEV,generator=gen)).clamp_(0,1)
        yield ((a-mean)/std).permute(0,3,1,2),y[ids],i

@torch.no_grad()
def predict(net,data,k,b,noise=0):
    net.eval()
    with torch.autocast(DEV,enabled=AMP):
        return torch.cat([net(x).float() for x,_,_ in batches(data,k,b,noise=noise)]).cpu()

def sync():
    if AMP: torch.cuda.synchronize()

def profile(net,data,k,b):
    x = next(batches(data,k,1))[0]
    mac = [0]
    def hook(m,inp,out):
        mac[0] += out.numel()*m.weight[0].numel()
    handles = [m.register_forward_hook(hook) for m in net.modules()
               if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))]
    with torch.no_grad(),torch.autocast(DEV,enabled=AMP):
        net(x)
        for h in handles: h.remove()
        for _ in range(10 if AMP else 1): net(x)
        times=[]
        for _ in range(50 if AMP else 2):
            sync()
            t=time.perf_counter()
            net(x)
            sync()
            times.append((time.perf_counter()-t)*1000)
    return dict(params=sum(p.numel() for p in net.parameters()),MACs=mac[0],
                latency_ms=float(np.median(times)),peak_MiB=torch.cuda.max_memory_allocated()/2**20 if AMP else 0)

def model(teacher,k):
    return build_model('resnet34' if teacher else 'mobilenetv2',k).to(DEV,memory_format=torch.channels_last)

def fit(d,method,data,k,ir,b,args):
    folder=d/method
    folder.mkdir(exist_ok=True)
    tstart=time.perf_counter()
    is_t=method=='Teacher'
    distill=method not in ('Teacher','CE')
    epochs=JOBS[d.name][method]
    if AMP: torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED)
    net=model(is_t,k)
    teacher=None
    if distill:
        prof=read(d/'Teacher/profile.pt')
        rc,mc=prof['r'].to(DEV),prof['m'].to(DEV)
    cfg=dict(num_classes=k,method={'CE':'ce_scratch','Vanilla':'vanilla_kd','CWTM':'cwtm_kd'}.get(method,'crad_kd'))
    crad=method in ('CRAD','NoGCR')
    lossfn=(CRADKDLoss(cfg,ir) if crad else BaselineDistillationLoss(cfg)).to(DEV)
    opt=torch.optim.SGD(net.parameters(),lr=(.05 if is_t else .025)*b/64,
                        momentum=.9,weight_decay=.0005,foreach=False)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    scaler=torch.amp.GradScaler('cuda',enabled=AMP)
    history=[]
    best=-1.
    resume=folder/'resume.pt'
    if resume.exists():
        state=read(resume)
        net.load_state_dict(state['net'])
        lossfn.load_state_dict(state['loss'])
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['sched'])
        scaler.load_state_dict(state['amp'])
        history,best=state['history'],state['best']
        del state
    cache=d/'cache'
    cache.mkdir(exist_ok=True)
    val_y=data[1][1].cpu()
    previous=sum(row['seconds'] for row in history)
    for e in range(len(history)+1,epochs+1):
        tic=time.perf_counter()
        net.train()
        lr=opt.param_groups[0]['lr']
        sums=torch.zeros(4,device=DEV)
        cached=None
        chunks=[]
        if distill:
            cp=cache/(prof['id']+'_'+str(e)+'.pt')
            if cp.exists() and not args.no_cache:
                cached=read(cp).to(DEV)
            elif teacher is None:
                teacher=model(True,k)
                teacher.load_state_dict(read(d/'Teacher/best.pt'))
                teacher.eval().requires_grad_(False)
        for x,y,i in batches(data[0],k,b,e):
            opt.zero_grad(set_to_none=True)
            feat=lt=None
            with torch.autocast(DEV,enabled=AMP):
                if distill:
                    if cached is not None:
                        out=cached[i:i+len(y)]
                        lt,feat=out[:,:k],out[:,k:]
                    else:
                        with torch.no_grad():
                            feat,lt=teacher(x,return_features=True)
                            if not args.no_cache:
                                chunks.append(torch.cat([lt,feat],1) if ir>1 else lt)
                logits=net(x)
            conflict=0.
            if is_t:
                ce=F.cross_entropy(logits.float(),y)
                kd=0.
                scaler.scale(ce).backward()
            else:
                if crad:
                    ce,kd,_=lossfn(logits,y,lt,feat,prof['temp'],rc,mc)
                else:
                    ce,kd,_=lossfn(logits,y,lt)
                conflict=backward_with_gcr(ce,kd,net,scaler,method=='CRAD')['conflict']
            scaler.step(opt)
            scaler.update()
            sums[0]+=ce.detach()*len(y)
            sums[1]+=kd.detach()*len(y) if torch.is_tensor(kd) else 0
            sums[2]+=(logits.detach().argmax(1)==y).sum()
            sums[3]+=conflict*len(y)
        sched.step()
        ce_avg,kd_avg,acc,rate=(sums/len(data[0][1])).tolist()
        if not math.isfinite(ce_avg+kd_avg): raise RuntimeError('Non-finite loss. Check the last successful epoch.')
        if chunks: save(cp,torch.cat(chunks).cpu())
        val=None
        if e%5==0 or e==epochs:
            val=100*(predict(net,data[1],k,b).argmax(1)==val_y).float().mean().item()
            if val>best:
                best=val
                save(folder/'best.pt',net.state_dict())
        history.append(dict(epoch=e,lr=lr,weighted_ce=ce_avg,weighted_kd=kd_avg,
                            train_pct=100*acc,val_pct=val,conflict_pct=100*rate if method=='CRAD' else None,
                            seconds=time.perf_counter()-tic))
        save(resume,dict(net=net.state_dict(),loss=lossfn.state_dict(),opt=opt.state_dict(),
                         sched=sched.state_dict(),amp=scaler.state_dict(),history=history,best=best))
        history[-1]['seconds']=time.perf_counter()-tic
        table(folder/'history.csv',history)
        elapsed=previous+time.perf_counter()-tstart
        val_text='-' if val is None else f'{val:.2f}%'
        print(f'{d.name} {method} {e}/{epochs} | train {100*acc:.2f}% | val {val_text} | {history[-1]["seconds"]:.1f}s | run remaining ~{elapsed/e*(epochs-e)/60:.1f} min',flush=True)
        if not args.smoke and (e%5==0 or e==epochs):
            progress(d.parent)
        if (ROOT/'PAUSE').exists():
            (ROOT/'PAUSE').unlink()
            print("Paused after checkpoint. Restart with the same launcher.")
            sys.exit(0)
    table(folder/'history.csv',history)
    net.load_state_dict(read(folder/'best.pt'))
    if is_t:
        z=predict(net,data[1],k,b)
        temp=TemperatureScaler().fit(z,val_y,lr=.5)
        rc,mc=compute_class_competence(z,val_y,k,temp)
        save(folder/'profile.pt',dict(temp=temp,r=rc,m=mc,id=uuid.uuid4().hex))
    test=predict(net,data[2],k,b)
    labels=data[2][1].cpu()
    output=dict(logits=test.numpy(),labels=labels.numpy())
    if is_t: output['temperature']=temp
    for s in [5,10,15]:
        zn=predict(net,data[2],k,b,s/100)
        output['noise_'+str(s)]=(zn.argmax(1)==labels).float().mean().item()*100
    np.savez_compressed(folder/'predictions.npz',**output)
    info=profile(net,data[2],k,b)
    info.update(best_val=best,epochs=epochs,seconds=previous+time.perf_counter()-tstart,batch=b)
    write(folder/'done.json',info)

def progress(out):
    completed=0
    seconds=0.
    for path in out.glob('*/*/history.csv'):
        with path.open() as f:
            rows=list(csv.DictReader(f))
        completed+=len(rows)
        seconds+=sum(float(r['seconds']) for r in rows)
    if not completed: return
    estimate=(TOTAL-completed)*seconds/completed/3600
    print(f'Overall {completed}/{TOTAL} | remaining at pooled epoch pace: {estimate:.2f} h (excludes setup and testing)')
    write(out/'progress.json',dict(completed=completed,training_hours=seconds/3600,
                                  remaining_hours_at_current_pace=estimate))

def probe(b):
    """Stress the online teacher and the more expensive long-tail loss before committing a batch."""
    torch.cuda.reset_peak_memory_stats()
    t=model(True,100).eval().requires_grad_(False)
    s=model(False,100)
    y=torch.arange(b,device=DEV)%100
    x=torch.randn((b,3,32,32),device=DEV).to(memory_format=torch.channels_last)
    fn=CRADKDLoss(dict(num_classes=100),50).to(DEV)
    opt=torch.optim.SGD(s.parameters(),lr=.025,momentum=.9)
    amp=torch.amp.GradScaler('cuda')
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            feat,lt=t(x,return_features=True)
            ls=s(x)
        ce,kd,_=fn(ls,y,lt,feat)
        backward_with_gcr(ce,kd,s,amp)
        amp.step(opt)
        amp.update()
    sync()
    free,total=torch.cuda.mem_get_info()
    room=free+torch.cuda.memory_reserved()-torch.cuda.max_memory_allocated()
    print(f'CRAD batch {b}, estimated headroom {room/2**20:.0f} MiB')
    return room>600*2**20

def main():
    global DEV,AMP,JOBS,TOTAL
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--report',action='store_true')
    p.add_argument('--no-cache',action='store_true')
    p.add_argument('--batch',type=int,choices=[32,64,128])
    p.add_argument('--short',action='store_true')
    args=p.parse_args()
    CASES,JOBS=schedule(args.short,args.smoke)
    TOTAL=sum(sum(v.values()) for v in JOBS.values())
    args.batch=args.batch or (64 if args.short else 128)
    out=ROOT/('smoke_only' if args.smoke else 'results')/('short' if args.short else 'full')
    out.mkdir(exist_ok=True,parents=True)
    write(out/"plan.json",JOBS)
    if args.report:
        import figures
        figures.report(out)
        if not args.smoke:
            from deliver import package
            package(out)
        return
    AMP=torch.cuda.is_available()
    if not AMP and not args.smoke: raise SystemExit('CUDA unavailable. Run START.bat and check NVIDIA driver.')
    DEV='cuda' if AMP else 'cpu'
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=AMP
    device=torch.cuda.get_device_name() if AMP else 'CPU'
    print('Device:',device,torch.__version__,flush=True)
    write(out/'environment.json',dict(device=device,python=platform.python_version(),torch=str(torch.__version__),
          torchvision=str(torchvision.__version__),cuda=torch.version.cuda,seed=SEED,smoke=args.smoke))
    policy=out/'initial_batch.json'
    if policy.exists():
        args.batch=json.loads(policy.read_text())
    elif AMP and not args.smoke:
        try:
            if not probe(args.batch): args.batch=32
        except torch.cuda.OutOfMemoryError:
            args.batch=32
        gc.collect()
        torch.cuda.empty_cache()
        write(policy,args.batch)
    print('Starting batch size',args.batch)
    for case,(k,ir) in CASES.items():
        d=out/case
        d.mkdir(exist_ok=True)
        methods=JOBS[case]
        if all((d/m/'done.json').exists() for m in methods):continue
        print('Preparing',case,flush=True)
        data=dataset(k,ir,d,args.smoke)
        import figures
        if not args.smoke: figures.eda(d)
        for m in methods:
            if (d/m/'done.json').exists():continue
            cfg=d/('teacher_batch.json' if m=='Teacher' else 'student_batch.json')
            b=json.loads(cfg.read_text()) if cfg.exists() else args.batch
            while True:
                gc.collect()
                if AMP: torch.cuda.empty_cache()
                try:
                    fit(d,m,data,k,ir,b,args)
                    write(cfg,b)
                    break
                except torch.cuda.OutOfMemoryError:
                    if b<=32 or cfg.exists() or (d/m/'resume.pt').exists():
                        raise RuntimeError('Close GPU-heavy apps and rerun START. Existing training settings preserved.')
                    print('First epoch exceeded VRAM. Retrying with batch 32.')
                    b=32
                    write(cfg,b)
        del data
        if not args.smoke:
            try:
                figures.summarize(d)
            except Exception as exc:
                print('Intermediate report postponed:',exc)
    import figures
    figures.report(out)
    if not args.smoke:
        from deliver import package
        package(out)
    print('Complete:',out)

if __name__=='__main__':
    main()
