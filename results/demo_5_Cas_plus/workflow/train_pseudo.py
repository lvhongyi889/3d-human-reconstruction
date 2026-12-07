"""Train native 1K CasDiffMVS from frozen COLMAP depth labels."""
import argparse
from collections import defaultdict, OrderedDict
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import original_trainer as base


class PreparedCaptures(base.Captures):
    def __init__(self, root, scans):
        self.root = root
        self.items, self.views, self.bounds = [], {}, {}
        self.hashes, self.cache, self.rejected = {}, OrderedDict(), {}
        for scan in scans:
            folder = root/scan
            receipt = json.loads((folder/'frozen.json').read_text())
            capture = json.loads((folder/'capture.json').read_text())
            assert receipt['depth_type'] == 'camera_Z_COLMAP_PatchMatch_filtered'
            assert receipt['registered_views'] == 36 and capture['resolution_wh'] == list(base.SIZE)
            self.hashes[scan] = base.sha(folder/'frozen.json')
            assert all(base.sha(folder/name) == sha for name,sha in receipt['hashes'].items()), scan
            self.bounds[scan] = tuple(capture['depth_bounds'])
            assert 0 < self.bounds[scan][0] < self.bounds[scan][1]
            eligible = set(receipt.get('eligible_references',
                [row['name'] for row in capture['cameras']]))
            self.rejected[scan] = receipt.get('rejected_references',{})
            assert eligible and len(eligible)+len(self.rejected[scan])==36
            for row in capture['cameras']:
                name = row['name']
                sources = capture['sources'][name]
                assert len(set(sources)) == 4 and name not in sources
                k = np.array(row['K'], dtype=np.float32)
                k[:2,2] -= .5
                pose = np.eye(4, dtype=np.float32)
                pose[:3] = row['cam_from_world']
                matrices = np.zeros((2,4,4), dtype=np.float32)
                matrices[0], matrices[1,:3,:3] = pose, k
                self.views[scan,name] = matrices, sources
                if name in eligible:
                    self.items.append((scan,name))
        assert len(set(self.items)) == len(self.items)

    def batch(self, keys, device='cuda'):
        photos, projections, depths, ranges = [], [], [], []
        for scan,name in keys:
            _, sources = self.views[scan,name]
            group = [name, *sources]
            photos.append(np.stack([self.rgb(scan,view).transpose(2,0,1) for view in group]))
            projections.append(np.stack([self.views[scan,view][0] for view in group]))
            target = np.zeros(base.SIZE[::-1], dtype=np.float32)
            lo, hi = self.bounds[scan]
            with np.load(self.root/scan/'labels'/(name+'.npz'), allow_pickle=False) as label:
                target.flat[label['indices']] = label['depth']
            assert np.isfinite(target).all()
            depths.append(target)
            ranges.append(np.linspace(1/hi,1/lo,384,dtype=np.float32))
        images = torch.from_numpy(np.stack(photos)).to(device).float().div_(255)
        matrices = torch.from_numpy(np.stack(projections)).to(device)
        target = torch.from_numpy(np.stack(depths)).to(device)
        output_cameras, output_depths, output_masks = {}, {}, {}
        for stage,stride in enumerate((8,4,2,1),1):
            name = f'stage{stage}'
            output_cameras[name] = matrices.clone()
            output_cameras[name][:,:,1,:2] /= stride
            output_depths[name] = target[:,::stride,::stride].contiguous()
            output_masks[name] = output_depths[name] > 0
            assert output_masks[name].flatten(1).any(1).all()
        return dict(imgs=list(images.unbind(1)), proj_matrices=output_cameras, depth=output_depths,
                    mask=output_masks, depth_values=torch.from_numpy(np.stack(ranges)).to(device))


@torch.inference_mode()
def evaluate(model, data, keys, people, label):
    model.eval()
    model.test = True
    scans = defaultdict(list)
    with torch.random.fork_rng(devices=[0]):
        for n,(scan,name) in enumerate(keys,1):
            item = data.batch([(scan,name)])
            torch.manual_seed(123 + int(scan)*100 + int(name[5:8]))
            depth = model(item['imgs'],item['proj_matrices'],item['depth_values'])['depth'][-1]
            truth = item['depth']['stage4']
            valid = item['mask']['stage4']
            foreground = np.asarray(Image.open(data.root/scan/'masks'/(name+'.png'))) > 0
            foreground = torch.from_numpy(foreground[None]).cuda()
            edge = base.boundary(foreground)
            error = (depth-truth).abs()/truth.clamp_min(1e-8)
            assert torch.isfinite(depth[valid]).all() and (depth[valid]>0).all()
            scores = {}
            for key, mask in [('absrel',valid),('contour_absrel',valid&edge),('interior_absrel',valid&~edge)]:
                if mask.any():
                    scores[key] = float(error[mask].mean())
            scores['supervision_coverage'] = float(valid.sum()/foreground.sum())
            scores['contour_supervision_coverage'] = float((valid&edge).sum()/edge.sum().clamp_min(1))
            scans[scan].append(scores)
            if n % 240 == 0:
                print(f'{label} {n}/{len(keys)} views', flush=True)
    def macro(rows):
        return {key:float(np.mean([row[key] for row in rows if key in row]))
                for key in sorted(set().union(*rows))}
    by_scan = {scan:macro(values) for scan,values in scans.items()}
    by_person = defaultdict(list)
    for scan,metrics in by_scan.items():
        by_person[people[scan]].append(metrics)
    by_person = {person:macro(rows) for person,rows in by_person.items()}
    return dict(overall=macro(list(by_person.values())), by_scan=by_scan, by_person=by_person,
                evaluated_views=len(keys), metric_scope='agreement with fixed COLMAP pseudo-depth')


def optimizer_step(model, optimizer, dataset, keys, batch):
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    for start in range(0,len(keys),batch):
        micro = keys[start:start+batch]
        loss, _ = base.loss_for(model,dataset.batch(micro),'A')
        portion = len(micro)/len(keys)
        (loss*portion).backward()
        total += float(loss.detach())*portion
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True))
    optimizer.step()
    return total,grad


def fixed_monitor(root, validation, people):
    by_person = {}
    for scan in sorted(validation.bounds):
        by_person.setdefault(people[scan],scan)
    keys = []
    eligible=set(validation.items)
    for scan in by_person.values():
        schedule = json.loads((root/'render_schedules'/f'{scan}.json').read_text())
        for layer in schedule['layers']:
            names = [name for name in layer['views'] if (scan,name) in eligible]
            keys.extend((scan,names[int(i)]) for i in np.linspace(0,len(names)-1,min(4,len(names))))
    return keys


def schedule(data,epoch):
    rng=np.random.default_rng([base.SEED,epoch])
    by_scan=defaultdict(list)
    for scan,name in data.items:
        by_scan[scan].append(name)
    shuffled={scan:rng.permutation(names) for scan,names in sorted(by_scan.items())}
    return [(str(scan),str(shuffled[scan][i])) for i in range(max(map(len,shuffled.values())))
            for scan in rng.permutation(list(shuffled)) if i<len(shuffled[scan])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--probe',nargs='+',metavar='TRAIN_SCAN')
    parser.add_argument('--probe-output',type=Path,help='Keep an isolated probe report outside the main workflow gate')
    parser.add_argument('--batch',type=int,choices=(1,2),default=2)
    args = parser.parse_args()
    root = args.root.resolve()
    args.upstream, args.checkpoint = root/'upstream', root/'official.ckpt'
    out = root/'runs'
    out.mkdir(exist_ok=True)
    people = {scan:row['person'] for row in json.loads((root/'person_assignments.json').read_text()) for scan in row['scans']}
    plan = json.loads((root/'training_plan.json').read_text())
    groups = {}
    for role, summary in plan['splits'].items():
        path = root/'splits'/f'{role}.json'
        assert base.sha(path)==summary['scan_list_sha256']
        groups[role] = json.loads(path.read_text())
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    base.seed_all()
    model = base.load_model(args)
    prepared = root/'prepared'
    if args.probe:
        assert set(args.probe)<=set(groups['train'])
        data = PreparedCaptures(prepared,args.probe)
        base.train_mode(model,True)
        optimizer = torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4)
        torch.cuda.reset_peak_memory_stats()
        order = schedule(data,0)
        history = []
        for n in range(20):
            begin = time.monotonic()
            keys = [order[i%len(order)] for i in range(n*8,n*8+8)]
            loss,grad = optimizer_step(model,optimizer,data,keys,args.batch)
            history.append(dict(update=n+1,loss=loss,gradient_norm=grad,seconds=time.monotonic()-begin,
                                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
            print(history[-1],flush=True)
        base.json_save(args.probe_output or out/'probe.json',dict(scans=args.probe,batch=args.batch,effective_batch=8,
            weights_discarded=True,updates=history))
        return
    probe = json.loads((out/'probe.json').read_text())
    assert probe['batch']==args.batch and len(probe['updates'])==20
    data = PreparedCaptures(prepared,groups['train'])
    validation = PreparedCaptures(prepared,groups['validation'])
    manifest = dict(plan_sha256=base.sha(root/'training_plan.json'), train=data.hashes, validation=validation.hashes,
                    train_eligible_views=len(data.items),validation_eligible_views=len(validation.items),
                    train_skipped_references=data.rejected,validation_skipped_references=validation.rejected)
    manifest_path = out/'dataset_manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text())==manifest
    else:
        base.json_save(manifest_path,manifest)
    monitor = fixed_monitor(root,validation,people)
    baseline_path = out/'validation_baseline.json'
    if not baseline_path.exists():
        base.json_save(baseline_path,evaluate(model,validation,validation.items,people,'official validation'))
    baseline = json.loads(baseline_path.read_text())['overall']
    rest = [p for name,p in model.named_parameters() if not name.startswith('feature.')]
    optimizer = torch.optim.AdamW([dict(params=model.feature.parameters(),lr=0.),dict(params=rest,lr=1e-5)],weight_decay=1e-4)
    resume = out/'last.pt'
    per_epoch = math.ceil(len(data.items)/8)
    updates = 4*per_epoch
    begin_at, best, stale = 0, baseline['absrel'], 0
    if resume.exists():
        state = torch.load(resume,weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        begin_at,best,stale = state['step'],state['best'],state['stale']
        torch.set_rng_state(state['cpu_rng'].cpu())
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
    orders = {}
    for step in range(begin_at,100+updates):
        main_step = step-100
        main_training = main_step>=0
        epoch,offset = divmod(main_step,per_epoch) if main_training else (0,step)
        epoch += int(main_training)
        if epoch not in orders:
            orders = {epoch:schedule(data,epoch)}
        if main_training:
            mult = (.1+.9*.5*(1+math.cos(math.pi*main_step/max(updates-1,1))))*min(1.,(main_step+1)/100)
            optimizer.param_groups[0]['lr'],optimizer.param_groups[1]['lr'] = 2e-6*mult,1e-5*mult
        base.train_mode(model,main_training)
        keys = orders[epoch][offset*8:(offset+1)*8]
        begin=time.monotonic()
        loss,grad = optimizer_step(model,optimizer,data,keys,args.batch)
        done = step+1
        main_done = max(0,done-100)
        if done==1 or done%5==0:
            status=dict(step=done,main_update=main_done,total_main_updates=updates,loss=loss,
                        grad_norm=grad,seconds=time.monotonic()-begin)
            print(status,flush=True)
            base.json_save(out/'status.json',status)
        full = main_done>0 and (main_done%1000==0 or main_done==updates)
        monitor_now = done==100 or (main_done>0 and main_done%250==0)
        if full or monitor_now:
            result = evaluate(model,validation,validation.items if full else monitor,people,f'validation {done}')
            base.json_save(out/f'validation_{done}.json',result)
            if full:
                row=result['overall']
                qualified=all(row[k]<=baseline[k]*1.02 for k in ('contour_absrel','interior_absrel'))
                if qualified and row['absrel']<best:
                    best,stale=row['absrel'],0
                    base.save_checkpoint(out/'best.ckpt',dict(model=model.state_dict(),update=main_done,validation=result,
                                        manifest_sha256=base.sha(manifest_path)))
                else:
                    stale+=1
        if done%100==0 or full:
            base.save_checkpoint(resume,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=done,
                best=best,stale=stale,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
        if stale>=4:
            break
    base.json_save(out/'training_complete.json',dict(main_updates=main_done,best_validation_absrel=best,
        selected='best.ckpt' if (out/'best.ckpt').exists() else 'official.ckpt',test_views_used=0))


if __name__=='__main__':
    main()
