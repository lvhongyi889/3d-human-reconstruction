"""Train CasDiffMVS plan three and score frozen validation and test patches."""

from collections import defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from worker import ROOT, PILOT, dump, read, role_index, sha

sys.path.insert(0,str(PILOT))
import model_adapter as pilot

OUT=ROOT/'results'
BASE=PILOT/'checkpoints/demo_5_Cas_plus_best.ckpt'
BASE_SHA='49893746843d0150593cd652ebf0e1b1b1ce4621b5a2bdee29e892056326dcda'
BUDGET=12000
PASSES=4
SAVE_EVERY=100
VAL_EVERY=600
WARMUP=300
MAX_CACHE_BYTES=6*2**30
SEED=20261209
CYCLE=('head','head','head','hand','hand','junction','junction','general')
WEIGHTS=dict(head=.45,hand=.25,junction=.20,general=.10)
SERVER_ARCHIVE=os.environ.get('PLAN3_SERVER_ARCHIVE')
VERIFIED_SERVER_PACKS=set()


def status(stage, **facts):
    dump(OUT/'status.json',dict(stage=stage,total_updates=BUDGET,updated=time.time(),**facts))


def model_checkpoint(path, data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(data,f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class PackedScan:
    def __init__(self, path):
        self.bundle=ZipFile(path)
        self.plans=json.loads(self.bundle.read('patches.json'))
        self.rgb={}

    def image(self, name):
        if name not in self.rgb:
            with Image.open(io.BytesIO(self.bundle.read(name))) as im:
                self.rgb[name]=np.asarray(im.convert('RGB')).copy()
        return self.rgb[name]

    def batch(self, row):
        if 'cropped_rgb' in row:
            photos=[self.image(name) for name in row['cropped_rgb']]
        else:
            photos=[]
            for view in row['group']:
                x,y=view['origin']
                photos.append(self.image('images/'+view['name'])[y:y+pilot.PH,x:x+pilot.PW])
        assert len(photos)==5 and all(a.shape==(pilot.PH,pilot.PW,3) for a in photos)
        with np.load(io.BytesIO(self.bundle.read(row['depth_file'])),allow_pickle=False) as depth_file:
            if 'q' in depth_file:
                quantized=depth_file['q'].astype(np.float32)
                lo,hi=row['bounds']
                depth=np.where(quantized>0,(quantized-1)/65534.0*(hi-lo)+lo,0.0).astype(np.float32)
            else:
                depth=np.zeros((pilot.PH,pilot.PW),np.float32)
                depth.flat[depth_file['index']]=depth_file['depth']
        sample=dict(rgb=np.stack([a.transpose(2,0,1) for a in photos]),depth=depth,
                    proj=np.asarray(row['proj'],np.float32),bounds=row['bounds'])
        batch=pilot.batch(sample)
        assert all(mask.any() for mask in batch['mask'].values())
        return batch

    def close(self):
        self.rgb.clear()
        self.bundle.close()


def load_corpus():
    official=role_index()
    while not (ROOT/'dataset_close.json').is_file():
        indexed=list((ROOT/'index').glob('*.json'))
        status('waiting_for_complete_dataset',indexed=len(indexed),candidate_scans=len(official),
               data_source='server_archive' if SERVER_ARCHIVE else 'relay')
        time.sleep(30)
    close=read(ROOT/'dataset_close.json')
    assert close['candidates']==811
    if SERVER_ARCHIVE:
        assert close.get('server_archive_verified') is True
    else:
        assert close.get('local_archive_verified') is True
    qualified=defaultdict(list)
    failures=[]
    all_artifacts={}
    for scan,item in sorted(official.items()):
        receipt=read(ROOT/'index'/f'{scan}.json')
        assert all(receipt[k]==v for k,v in item.items())
        all_artifacts[scan]=receipt
        if receipt['status']=='qualified':
            assert receipt['resolution_wh']==[1536,2048] and receipt['sfm_views']==36 and receipt['attempted_label_views']==36
            if item['role']!='train':
                monitor=read(ROOT/'monitors'/f'{scan}.json')
                assert monitor['source_sha256']==receipt['sha256'] and monitor['role']==item['role']
            qualified[item['role']].append(receipt)
        else:
            failures.append(receipt)
    manifest=dict(base_sha256=BASE_SHA,updates=BUDGET,passes=PASSES,warmup=WARMUP,
                  validation_every=VAL_EVERY,microbatch=1,accumulation=len(CYCLE),precision='FP32 with TF32',
                  input_wh=[1536,2048],patch_wh=[pilot.PW,pilot.PH],seed=SEED,
                  initial_learning_rates=dict(feature=2e-6,remainder=1e-5),validation_weights=WEIGHTS,
                  candidates=len(official),qualified={k:len(v) for k,v in qualified.items()},failures=failures,
                  archive_receipts=all_artifacts,data_source='server_archive' if SERVER_ARCHIVE else 'relay')
    missing={role:sorted({r['person'] for r in official.values() if r['role']==role}
                         - {r['person'] for r in qualified[role]}) for role in ('train','validation','test')}
    manifest['people_without_qualified_scan']=missing
    dump(OUT/'dataset.json',manifest)
    if any(missing.values()):
        status('needs_identity_repair',missing=missing,qualified=manifest['qualified'])
        return None,None
    return qualified,sha(OUT/'dataset.json')


def person_balanced_batches(items):
    people=defaultdict(list)
    for item in items:
        people[item['person']].append(item)
    people=sorted(people.items())
    for turn in range(PASSES):
        rng=np.random.default_rng(SEED+turn)
        shuffled=[people[i] for i in rng.permutation(len(people))]
        per_person,extra=divmod(BUDGET//PASSES,len(shuffled))
        jobs=[]
        for person_index,(_, scans) in enumerate(shuffled):
            total=per_person+int(person_index<extra)
            per_scan,left=divmod(total,len(scans))
            assert per_scan>0,'Each qualified scan must be sampled'
            order=rng.permutation(len(scans))
            jobs.extend((scans[idx],per_scan+int(i<left)) for i,idx in enumerate(order))
        jobs=[jobs[i] for i in rng.permutation(len(jobs))]
        total_bytes, group, shard_id=0,[],0
        for item,num in jobs:
            if group and total_bytes+item['bytes']>MAX_CACHE_BYTES:
                yield f'pass{turn+1}_shard{shard_id+1}',group
                total_bytes,group,shard_id=0,[],shard_id+1
            assert item['bytes']<MAX_CACHE_BYTES
            group.append((item,num))
            total_bytes+=item['bytes']
        if group:
            yield f'pass{turn+1}_shard{shard_id+1}',group


def open_cache(token, jobs, done):
    if SERVER_ARCHIVE:
        folder=Path(SERVER_ARCHIVE)/'packs/train'
        status('verifying_server_shard',updates=done,shard=token,scan_count=len(jobs))
        for item,_ in jobs:
            path=folder/f"{item['scan']}.zip"
            assert path.stat().st_size==item['bytes'], path
            if path not in VERIFIED_SERVER_PACKS:
                assert sha(path)==item['sha256'], path
                VERIFIED_SERVER_PACKS.add(path)
        return folder
    cache=ROOT/'cache'
    selected={r['scan'] for r,_ in jobs}
    for path in cache.glob('*.zip'):
        if path.stem not in selected:
            path.unlink()
    items=[dict(scan=r['scan'],role=r['role'],sha256=r['sha256'],bytes=r['bytes']) for r,_ in jobs]
    dump(ROOT/'lease.json',dict(token=token,items=items))
    status('waiting_for_training_shard',updates=done,shard=token,scan_count=len(items))
    while True:
        marker=ROOT/'lease_ready.json'
        if marker.is_file() and read(marker)['token']==token:
            bad=[]
            for item in items:
                path=cache/f"{item['scan']}.zip"
                if not path.is_file() or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
                    path.unlink(missing_ok=True)
                    bad.append(item['scan'])
            if not bad:
                break
            marker.unlink(missing_ok=True)
            # Force retransmission even if the relay already served the failed token.
            token=token+'_retry'
            dump(ROOT/'lease.json',dict(token=token,items=items))
            print('SHARD_HASH_RETRY',bad,flush=True)
        time.sleep(15)
    return cache


@torch.inference_mode()
def evaluate(model, items, tag, step):
    model.eval()
    model.test=True
    scores=defaultdict(lambda:defaultdict(list))
    rows=[]
    with torch.random.fork_rng(devices=[0]):
        for item in items:
            scan=item['scan']
            p=ROOT/'monitors'/f'{scan}.zip'
            receipt=read(ROOT/'monitors'/f'{scan}.json')
            assert p.stat().st_size==receipt['bytes']
            assert sha(p)==receipt['sha256']
            data=PackedScan(p)
            try:
                for row in data.plans:
                    torch.manual_seed(SEED+int(scan)*100+int(row['view'][5:8]))
                    batch=data.batch(row)
                    pred=model(batch['imgs'],batch['proj_matrices'],batch['depth_values'])['depth'][-1]
                    valid=batch['mask']['stage4']
                    truth=batch['depth']['stage4'][valid]
                    z=pred[valid]
                    assert torch.isfinite(z).all() and (z>0).all()
                    error=float(((z-truth).abs()/truth).mean())
                    scores[row['tag']][item['person']].append(error)
                    rows.append(dict(scan=scan,person=item['person'],region=row['tag'],view=row['view'],
                                     absrel=error,valid_fraction=row['valid_fraction']))
            finally:
                data.close()
    by_region={region:float(np.mean([np.mean(vals) for vals in owners.values()]))
               for region,owners in scores.items()}
    assert set(by_region)==set(WEIGHTS)
    summary=dict(label=tag,update=step,scans=len(items),patches=len(rows),
                 by_region=by_region,metric='person-macro AbsRel vs frozen COLMAP pseudo-Z',
                 score=sum(WEIGHTS[k]*by_region[k] for k in WEIGHTS),rows=rows)
    print('EVALUATION',tag,step,summary['score'],summary['by_region'],flush=True)
    return summary


def rate(step):
    if step<=WARMUP:
        return .1+.9*step/WARMUP
    progress=(step-WARMUP)/(BUDGET-WARMUP)
    return .1+.9*(1+math.cos(math.pi*progress))/2


def update(model,optimizer,dataset,selected,step):
    torch.manual_seed(SEED+step)
    pilot.base.train_mode(model,True)
    opt_scale=rate(step)
    for group,base_lr in zip(optimizer.param_groups,(2e-6,1e-5)):
        group['lr']=base_lr*opt_scale
    optimizer.zero_grad(set_to_none=True)
    loss_sum=0.
    for scan,row in selected:
        loss,_=pilot.base.loss_for(model,dataset(scan).batch(row),'A')
        (loss/len(CYCLE)).backward()
        loss_sum+=float(loss.detach())/len(CYCLE)
    gradient=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True))
    optimizer.step()
    return loss_sum,gradient


def main():
    OUT.mkdir(exist_ok=True)
    assert sha(BASE)==BASE_SHA
    data,index_sha=load_corpus()
    if data is None:
        return
    assert BUDGET%PASSES==0
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    pilot.base.seed_all()
    checkpoint=torch.load(BASE,map_location='cpu',weights_only=True)
    model=pilot.CasDiffMVS(pilot.base.model_options(),test=False)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in checkpoint['model'].items()},strict=True)
    model.cuda()
    del checkpoint
    feature=list(model.feature.parameters())
    remainder=[p for name,p in model.named_parameters() if not name.startswith('feature.')]
    optimizer=torch.optim.AdamW([dict(params=feature,lr=2e-6),dict(params=remainder,lr=1e-5)],weight_decay=1e-4)
    last=OUT/'last.ckpt'
    best=OUT/'best.ckpt'
    validation_file=OUT/'validation.json'
    validation=read(validation_file) if validation_file.is_file() else []
    completed=0
    if last.is_file():
        resume=torch.load(last,map_location='cuda',weights_only=True)
        assert resume['dataset_sha256']==index_sha and resume['source_sha256']==BASE_SHA
        model.load_state_dict(resume['model'],strict=True)
        optimizer.load_state_dict(resume['optimizer'])
        completed=resume['update']
        del resume
    best_score=math.inf
    if best.is_file():
        recovered=torch.load(best,map_location='cpu',weights_only=True)
        assert recovered['dataset_sha256']==index_sha
        best_score=recovered['score']
        del recovered
    if not (OUT/'baseline.json').exists():
        assert completed==0
        status('baseline_validation',updates=0)
        dump(OUT/'baseline.json',evaluate(model,data['validation'],'baseline',0))

    def save(step):
        model_checkpoint(last,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),update=step,
                                  dataset_sha256=index_sha,source_sha256=BASE_SHA))

    def validate(step):
        nonlocal best_score
        if any(row['update']==step for row in validation):
            return
        status('validation',updates=step)
        candidate=evaluate(model,data['validation'],'official_validation',step)
        if candidate['score']<best_score:
            best_score=candidate['score']
            model_checkpoint(best,dict(model=model.state_dict(),update=step,score=best_score,
                                       source_sha256=BASE_SHA,dataset_sha256=index_sha))
        validation.append(candidate)
        dump(validation_file,validation)

    if completed and completed%VAL_EVERY==0:
        validate(completed)
    steps_file=OUT/'steps.jsonl'
    if steps_file.is_file():
        durable=[line for line in steps_file.read_text().splitlines() if json.loads(line)['update']<=completed]
        steps_file.write_text(''.join(line+'\n' for line in durable))
    step=0
    schedule=list(person_balanced_batches(data['train']))
    assert sum(num for _,rows in schedule for _,num in rows)==BUDGET
    for token,jobs in schedule:
        end=step+sum(count for _,count in jobs)
        if end<=completed:
            step=end
            continue
        cache=open_cache(token,jobs,completed)
        lru={}
        paths={r['scan']:cache/f"{r['scan']}.zip" for r,_ in jobs}

        def dataset(scan):
            if scan in lru:
                lru[scan]=lru.pop(scan)
            else:
                if len(lru)>=3:
                    lru.pop(next(iter(lru))).close()
                lru[scan]=PackedScan(paths[scan])
            return lru[scan]

        candidates=defaultdict(list)
        local={}
        for scan,path in paths.items():
            with ZipFile(path) as pack:
                plans=json.loads(pack.read('patches.json'))
            local[scan]=defaultdict(list)
            for row in plans:
                pair=(scan,row)
                local[scan][row['tag']].append(pair)
                candidates[row['tag']].append(pair)
        try:
            for item,count in jobs:
                scan=item['scan']
                for _ in range(count):
                    step+=1
                    if step<=completed:
                        continue
                    tick=time.monotonic()
                    rng=np.random.default_rng(SEED+step)
                    selected=[]
                    for tag in rng.permutation(CYCLE):
                        possible=local[scan][tag] or candidates[tag] or [p for v in local[scan].values() for p in v]
                        selected.append(possible[int(rng.integers(len(possible)))])
                    loss,gradient=update(model,optimizer,dataset,selected,step)
                    row=dict(update=step,sample=scan,shard=token,loss=loss,gradient_norm=gradient,
                             seconds=time.monotonic()-tick,patch_regions=[r['tag'] for _,r in selected],
                             peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                    with steps_file.open('a',encoding='utf-8') as file:
                        file.write(json.dumps(row,allow_nan=False)+'\n')
                    if step==1 or step%10==0:
                        status('training',updates=step,shard=token,sample=scan,loss=loss)
                        print('TRAIN_UPDATE',row,flush=True)
                    if step%SAVE_EVERY==0:
                        save(step)
                    if step%VAL_EVERY==0:
                        validate(step)
            save(step)
        finally:
            for data_handle in lru.values():
                data_handle.close()
    assert step==BUDGET and best.is_file()
    dump(ROOT/'lease.json',dict(closed=True))
    status('held_out_test',updates=BUDGET)
    winner=torch.load(best,map_location='cuda',weights_only=True)
    model.load_state_dict(winner['model'],strict=True)
    best_test=evaluate(model,data['test'],'sealed_test_best',winner['update'])
    origin=torch.load(BASE,map_location='cpu',weights_only=True)['model']
    model.load_state_dict({k.removeprefix('module.'):v for k,v in origin.items()},strict=True)
    base_test=evaluate(model,data['test'],'sealed_test_baseline',0)
    dump(OUT/'test.json',dict(best=best_test,baseline=base_test,best_sha256=sha(best),dataset_sha256=index_sha))
    status('complete',updates=BUDGET,best_update=winner['update'],best_sha256=sha(best))


if __name__=='__main__':
    main()
