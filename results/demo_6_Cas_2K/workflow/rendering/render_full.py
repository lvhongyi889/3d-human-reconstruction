"""Render the approved plan-three 4K captures, keeping render geometry on Windows."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]
OUTPUT=Path(os.environ.get('PLAN3_RENDER_OUTPUT', str(HERE/'rendered_4k')))
SIZE=(3072,4096)
SPLIT=HERE.parent/'casdiffmvs_plan3_2k/splits/person_split_manifest.json'
sys.path.insert(0,str(REPO/'core_pipeline/experiments'))
from render_thuman import orbit,read_obj,unit
from render_thuman_raster import rasterize

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def render(scan,archive,role):
    done=OUTPUT/scan
    record=HERE/'render_receipts'/f'{scan}.json'
    if done.is_dir():
        if not record.is_file():
            old=HERE.parent/'pilot'/f'render_{scan}.json'
            if not old.is_file():
                raise FileNotFoundError(f'Existing capture lacks a render receipt: {done}')
            receipt=json.loads(old.read_bytes())
        else:
            receipt=json.loads(record.read_bytes())
        assert receipt['split']==role
        assert all(sha(done/name)==digest for name,digest in receipt['rgb_sha256'].items())
        if not record.is_file():
            shutil.copyfile(old,record)
        return scan
    seed=np.random.SeedSequence([20261209,int(scan)])
    rng=np.random.default_rng(seed)
    counts=[(a,b,36-a-b) for a in range(9,16) for b in range(9,16) if 9<=36-a-b<=15]
    counts=counts[int(rng.integers(len(counts)))]
    baselines=[float(rng.uniform(10,25)),0.,float(rng.uniform(-10,-5))]
    layers=[]
    file_idx=0
    for count,base in zip(counts,baselines):
        gaps=rng.uniform(.8,1.2,count)
        gaps*=360/gaps.sum()
        while not ((gaps>=15).all() and (gaps<=55).all()):
            gaps=rng.uniform(.8,1.2,count)
            gaps*=360/gaps.sum()
        az=(float(rng.uniform(0,360))+np.r_[0,gaps[:-1].cumsum()])%360
        theta=np.deg2rad(az)
        tilt=rng.uniform(-3,3,count)
        phase=rng.uniform(0,2*np.pi,2)
        radius=1.9*(1+rng.uniform(.035,.05)*np.cos(2*theta+phase[0])+rng.uniform(.015,.03)*np.sin(3*theta+phase[1]))
        views=[]
        for a,y,r,t in zip(az,theta,radius,tilt):
            elevation=base+t
            center=np.array([r*np.sin(y),r*np.tan(np.deg2rad(elevation)),r*np.cos(y)])
            forward=unit(-center)
            right=unit(np.cross(forward,[0,1,0]))
            rotation=np.array([right,np.cross(forward,right),forward])
            views.append(dict(name=f'view_{file_idx:03d}.png',azimuth=float(a),elevation=float(elevation),radius=float(r),center=center,rotation=rotation))
            file_idx+=1
        layers.append(dict(baseline=base,count=count,gaps=gaps.tolist(),views=views))
    assert file_idx==36
    with tempfile.TemporaryDirectory(dir=OUTPUT,prefix=f'.{scan}-') as t, ZipFile(archive) as source:
        t=Path(t)
        mesh=t/'source.obj'
        with source.open(f'{scan}/{scan}.obj') as file,mesh.open('wb') as out:
            shutil.copyfileobj(file,out)
        vertices,uv,faces,face_uvs=read_obj(mesh)
        mesh.unlink()
        with source.open(f'{scan}/material0.jpeg') as f,Image.open(f) as image:
            texture=np.asarray(image.convert('RGB'))[::-1].copy()
        ext=np.ptp(vertices,axis=0)
        if ext[2]>ext[1]:
            vertices=vertices[:,[0,2,1]]*[1,1,-1]
        height=np.ptp(vertices[:,1])
        vertices=(vertices-(vertices.min(0)+vertices.max(0))/2)/height
        k=np.asarray(orbit(SIZE[1], 'three-level-symmetric')[0][0]['K'])
        scale=1.
        for view in (v for l in layers for v in l['views']):
            x,y,z=(vertices@view['rotation'].T).T
            needed=max(np.max(np.abs(x)*k[0,0]/(SIZE[0]/2-20)-z),np.max(np.abs(y)*k[1,1]/(SIZE[1]/2-20)-z))
            scale=max(scale,float(needed/np.linalg.norm(view['center']))+1e-5)
        images=t/'rgb'
        images.mkdir()
        hashes={}
        for view in (v for l in layers for v in l['views']):
            center=view.pop('center')*scale
            rot=view.pop('rotation')
            points=vertices @ rot.T-rot@center
            z=np.ascontiguousarray(points[:,2])
            assert z.min()>0
            projected=(points@k.T)[:,:2]/z[:,None]
            rgb,depth=rasterize(projected,z,face_uvs,faces,uv,texture,*SIZE)
            visible=np.isfinite(depth)
            assert visible.any() and not any([visible[0].any(),visible[-1].any(),visible[:,0].any(),visible[:,-1].any()])
            p=images/view['name']
            Image.fromarray(rgb).save(p,compress_level=2)
            hashes[p.name]=sha(p)
            print(scan,len(hashes),'/36',flush=True)
        pending=record.with_suffix('.tmp')
        pending.write_text(json.dumps(dict(scan=scan,wh=SIZE,split=role,layers=layers,rgb_sha256=hashes),indent=2)+'\n',encoding='utf-8')
        pending.replace(record)
        images.rename(done)
    return scan


def main():
    import argparse
    from collections import deque
    from concurrent.futures import FIRST_COMPLETED, wait
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (HERE/'render_receipts').mkdir(exist_ok=True)
    splits=json.loads(SPLIT.read_bytes())['splits']
    mesh_root=Path(os.environ.get('PLAN3_PERSON_PACKAGES', str(REPO/'data/thuman21_model/person_packages')))
    by_role={}
    seen=set()
    for role in ('train','validation','test'):
        people=splits[role]['persons']
        assert not seen.intersection(x['person'] for x in people)
        seen.update(x['person'] for x in people)
        # First round gives each identity a capture before its remaining poses.
        by_role[role]=deque((scan,mesh_root/p['archive'],role)
                             for i in range(max(len(p['scans']) for p in people))
                             for p in people for scan in p['scans'][i:i+1])
    schedule=[]
    cycle=('train','train','train','train','validation','test')
    while any(by_role.values()):
        for role in cycle:
            if by_role[role]:
                schedule.append(by_role[role].popleft())
    assert len(seen)==103 and len(schedule)==811 and len({r[0] for r in schedule})==811
    queue=HERE/'render_queue.json'
    pending=queue.with_suffix('.tmp')
    pending.write_text(json.dumps([{'scan':s,'role':role,'ordinal':i} for i,(s,_,role) in enumerate(schedule)],
                                  indent=2)+'\n',encoding='utf-8')
    pending.replace(queue)
    source=iter(schedule)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending={}
        def add():
            job=next(source,None)
            if job is not None:
                pending[pool.submit(render,*job)]=job
        for _ in range(args.workers):
            add()
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                scan,_,role=pending.pop(future)
                try:
                    assert future.result()==scan
                except Exception as error:
                    failure=HERE/'render_receipts'/f'{scan}.error.json'
                    failure.write_text(json.dumps(dict(scan=scan,role=role,error=repr(error)))+'\n',encoding='utf-8')
                    print('RENDER_FAILED',role,scan,repr(error),flush=True)
                else:
                    print('RENDER_READY',role,scan,flush=True)
                add()

if __name__=='__main__':
    main()
