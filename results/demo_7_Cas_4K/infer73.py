from pathlib import Path
import sys,time,os,fcntl,json,hashlib,io
import numpy as np
from PIL import Image
import torch
from checkmodel import model
from functools import lru_cache
import zipfile,zstandard as zs,shutil
lock=open('train.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
out=Path('../blind73').resolve();out.mkdir(exist_ok=True)
base=Path('../../validation').resolve()
scans='0041 0165 0262 0326 0365'.split()
H,W=4096,3072
sha=lambda b:hashlib.sha256(b).hexdigest()
script=sha(Path(__file__).read_bytes())
model.test=True;model.cuda().eval()
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
weights={}
keys=['0','12000']+[str(i) for i in range(200,12000,200)]
roi=Path('../roi73.zip').read_bytes()
with zipfile.ZipFile(io.BytesIO(roi)) as zf: masks={k:zf.read(k) for k in zf.namelist()}
manifest=json.loads(Path('formal_A/manifest.json').read_bytes())
trainsha=sha(json.dumps(manifest,sort_keys=True).encode())
assert not set(scans)&{a['scan'] for a in manifest['rows']}
for key in keys:
 path=Path('best.ckpt' if key=='0' else 'formal_A/step'+key+'.ckpt')
 data=path.read_bytes()
 ck=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
 assert ck.get('step',ck.get('update'))==(9600 if key=='0' else int(key))
 if key!='0':assert ck['sha']==trainsha
 weights[key]=(sha(data),ck['model'])
assert len(set(v[0] for v in weights.values()))==61
allowed={base/n/'capture.json' for n in scans}|{base/n/'images'/f'view_{i:03}.png' for i in range(36) for n in scans}
def audit(ev,args):
 if ev=='open' and isinstance(args[0],(str,bytes)):
  p=Path(os.fsdecode(args[0])).resolve()
  if p.is_relative_to(base.parent) and p not in allowed and not p.is_relative_to(out.resolve()):raise PermissionError(str(p))
sys.addaudithook(audit)
@lru_cache(36)
def image(path):
 data=path.read_bytes()
 with Image.open(io.BytesIO(data)) as im:
  assert im.size==(W,H)
  return torch.tensor(np.array(im.convert('RGB')),dtype=torch.uint8).permute(2,0,1).contiguous(),sha(data)
@torch.inference_mode()
def run(ims,proj,bounds,seed):
 assert model.test and not any(m.training for m in model.modules())
 torch.manual_seed(seed)
 pred=model(ims,proj,bounds)
 z=pred['depth'][-1].reshape(H,W)
 conf=pred['photometric_confidence'][-1].reshape(H,W)
 assert z.isfinite().all() and (z>0).all() and conf.isfinite().all()
 return z.float().cpu().numpy(),conf.float().cpu().numpy()
start=time.time();entries=[]
for n in scans:
 root=base/n
 data=(root/'capture.json').read_bytes();cap=json.loads(data)
 assert sha(data)==masks[n+'.sha'].decode()
 cams={c['name']:c for c in cap['cameras']}
 assert cap['sample']==n and len(cams)==36 and cap['resolution_wh']==[W,H]
 lo,hi=cap['depth_bounds']
 bounds=torch.linspace(1/hi,1/lo,384,device='cuda')[None]
 for i in range(36):
  ref=f'view_{i:03}.png';names=[ref]+cap['sources'][ref]
  assert len(set(names))==len(names)==5
  mat=np.zeros((1,5,2,4,4),'f');ims=[];rgb=[]
  for j,name in enumerate(names):
   im,h=image(root/'images'/name);rgb.append(h)
   ims.append(im[None].cuda().float().div_(255))
   mat[0,j,0]=np.eye(4);mat[0,j,0,:3]=np.asarray(cams[name]['cam_from_world'])[:3]
   mat[0,j,1,:3,:3]=cams[name]['K']
  proj={}
  for j,s in enumerate([8,4,2,1],1):
   x=torch.tensor(mat,device='cuda');x[:,:,1,:2]/=s;proj['stage'+str(j)]=x
  seed=20261219+int(n)*100+i
  keep=np.unpackbits(np.frombuffer(masks[f'{n}_{i:02}'],dtype='u1')).reshape(H,W).astype(bool)
  for key,(wh,sd) in weights.items():
   ident=f'{n}_{i:02}_{key}';path=out/(ident+'.zst');meta=path.with_suffix('.json')
   info=dict(id=ident,script=script,weight=wh,camera=sha(data),rgb=rgb,views=names,seed=seed,roi=sha(roi) )
   if meta.exists():
    row=json.loads(meta.read_bytes())
    assert all(row[k]==v for k,v in info.items()) and sha(path.read_bytes())==row['digest']
   else:
    model.load_state_dict(sd,strict=True)
    t=time.time()
    z,c=run(ims,proj,bounds,seed)
    sec=time.time()-t
    raw=z[keep].tobytes()
    compressed=zs.ZstdCompressor(level=2,write_checksum=True).compress(raw)
    assert zs.ZstdDecompressor().decompress(compressed)==raw
    path.with_suffix('.tmp').write_bytes(compressed)
    path.with_suffix('.tmp').replace(path);path.chmod(0o444)
    row=dict(**info,full=sha(z.tobytes()),raw=sha(raw),pixels=int(keep.sum()),digest=sha(path.read_bytes()),seconds=sec,peak=torch.cuda.max_memory_allocated(),time=time.time())
    meta.with_suffix('.tmp').write_text(json.dumps(row));meta.with_suffix('.tmp').replace(meta)
    if len(entries)%10==0:print(ident,len(entries)+1,round(sec,3),round(time.time()-start,2),row['peak'])
   entries.append(row)
 image.cache_clear()
assert len(entries)==len({x['id'] for x in entries})==10980
for row in entries:
 path=out/(row['id']+'.zst')
 b=path.read_bytes()
 assert sha(b)==row['digest'] and sha(zs.ZstdDecompressor().decompress(b))==row['raw']
seal=out/'frozen.json'
if not seal.exists():
 tmp=out/'seal.tmp'
 tmp.write_text(json.dumps(dict(rows=entries,models={k:v[0] for k,v in weights.items()},time=time.time(),roi=sha(roi))))
 tmp.replace(seal);seal.chmod(0o444)
assert json.loads(seal.read_bytes())['rows']==entries
(out/'frozen.sha256').write_text(sha(seal.read_bytes()))
print('FROZEN',len(entries),time.time()-start)
