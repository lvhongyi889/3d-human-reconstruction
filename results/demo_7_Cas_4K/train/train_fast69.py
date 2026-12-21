import sys,os,torch,time,math,random,json,hashlib,fcntl,traceback
import numpy as np
from pathlib import Path
from PIL import Image
from checkmodel import model,model_options
from models.loss import compute_inverse_loss
from models.module import depth_to_disp
from collections import Counter
root=Path.cwd().parent
import csv
cfgA=json.loads(Path('formal_A.json').read_bytes().decode('utf-8-sig'))
assert cfgA==json.loads('{"experiment":"formal_A","variant":"A","steps":12000,"seed":20261218,"initial":"best.ckpt","initial_sha256":"5ffbcbf8d90867288337fa6a8f340596d7e920a0e55eeaff2ce3cd8b744e981a","initial_update":9600,"supervision":"native_4k_only","valid_C":1,"region_weight":1,"fill_2k":false,"mesh_input":false,"micro_batch":1,"accumulate":8,"quota_per_40":[12,10,8,6,4],"checkpoint_interval":200,"validation_interval":600,"optimizer":"AdamW","lr":[0.000001,0.000005],"warmup":300,"weight_decay":0.0001,"clip_grad":2,"split_sha256":"4471516d6262d2fa1ba9368d1d90a9217ecce6c19a37a0521fdfb1a742b75659"}')
assert hashlib.sha256(Path('full14.csv').read_bytes()).hexdigest()==cfgA['split_sha256']
valid={a['scan'] for a in csv.DictReader(Path('full14.csv').open())}
assert len(valid)==641
phase=cfgA['experiment'];variant='A';budget=cfgA['steps']
scans=Path('train_A_scans.txt').read_text(encoding='utf-8-sig').split()
assert scans and len(set(scans))==len(scans) and set(scans)<=valid
out=Path(phase);out.mkdir(exist_ok=True)
lock=open('train.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def log(**kw):
 row=dict(phase=phase,variant=variant,budget=budget,time=time.time(),**kw)
 tmp=out/'status.tmp';tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(out/'status.json')
 print(json.dumps(row),flush=True)
def weighted(result,batch,unit=False):
 ds=result['depth'];cs=iter(result['conf']);loss=0
 assert len(ds)==10
 lo=1/batch['depth_values'][:,-1,None,None];hi=1/batch['depth_values'][:,0,None,None]
 for i,stage in enumerate([1,2,2,2,2,3,3,3,3,4]):
  k='stage'+str(stage);mask=batch['mask'][k];z=batch['depth'][k]
  x=depth_to_disp(ds[i],lo,hi)
  y=depth_to_disp(torch.where(mask,z,hi),lo,hi)
  ell=(x-y).abs()
  if i in (2,3,4,6,7,8):
   u=(1-next(cs)).clamp_min(1e-6)
   ell=ell/u+.05*u.log()
  c,r=batch['weights'][k]
  if unit:c,r=torch.ones_like(c),torch.ones_like(r)
  part=(ell[mask]*c[mask]*r[mask]).sum()/r[mask].sum().clamp_min(1e-8)
  loss=loss+.9**(9-i)*part
 return loss
def pure4k(f):
 d=np.where(f['C']==1,f['depth'],0).astype('f')
 assert np.isfinite(d).all() and (d>=0).all() and (d[::8,::8]>0).any()
 return d,(d>0).astype('f'),np.ones_like(d)
from functools import lru_cache
import concurrent.futures as futures
import zstandard as zstd
from collections import deque
@lru_cache(641)
def cacheinfo(n):
 r=root/'rgb69'/n
 if not (r/'index.json').is_file():return {}
 info=json.loads((r/'index.json').read_bytes())
 if info['token']!=(root/n/'ok').read_text():return {}
 return info['hashes']
def cached_rgb(a,w,h):
 try:
  n=a['scan'];key=a['id']
  hsh=cacheinfo(n).get(key)
  if not hsh:return None
  b=(root/'rgb69'/n/(key+'.zst')).read_bytes()
  if hashlib.sha256(b).hexdigest()!=hsh:return None
  raw=zstd.ZstdDecompressor().decompress(b)
  return np.frombuffer(raw,dtype='u1').reshape(5,h,w,3)
 except (OSError,ValueError,zstd.ZstdError,KeyError):return None
@lru_cache(80)
def load(i):
 a=rows[i];r=root/a['scan'];w,h=a['width'],a['height'];images=[]
 rgb=cached_rgb(a,w,h)
 proj=np.zeros((5,2,4,4),'f')
 for j,o in enumerate(a['group']):
  x,y=o['origin']
  if rgb is not None:images.append(rgb[j].transpose(2,0,1))
  else:
   with Image.open(r/'images'/o['name']) as f:images.append(np.asarray(f.crop((x,y,x+w,y+h)).convert('RGB')).transpose(2,0,1))
  proj[j,0]=np.eye(4);proj[j,0,:3]=o['cam_from_world'];proj[j,1,:3,:3]=o['K']
 with np.load(r/(a['id']+'.sample.npz')) as f:d,c,rw=pure4k(f)
 l,t=a['bounds'];m=d>0
 assert m.any() and np.isfinite(d).all() and np.array_equal(c>0,m)
 return np.stack(images),proj,d,c,rw,np.linspace(1/t,1/l,384,dtype='f')
def ahead(plan):
 with futures.ThreadPoolExecutor(max_workers=4) as pool:
  it=iter(plan);q=deque()
  for _ in range(min(len(plan),16)):q.append(pool.submit(load,next(it)))
  while q:
   item=q.popleft().result()
   ix=next(it,None)
   if ix is not None:q.append(pool.submit(load,ix))
   yield item
def batch(i,inputs):
 im,pr,d,c,r,bounds=[torch.as_tensor(x,device='cuda') for x in inputs]
 res=dict(imgs=list(im[:,None].float().div_(255)),proj_matrices={},depth={},mask={},weights={},depth_values=bounds[None])
 for j,s in enumerate([8,4,2,1],1):
  k='stage'+str(j);p=pr[None].clone();p[:,:,1,:2]/=s
  z=d[None,::s,::s].contiguous();res['depth'][k]=z;res['mask'][k]=z>0
  res['weights'][k]=(c[None,::s,::s],r[None,::s,::s]);res['proj_matrices'][k]=p
 return res
def train():
 global rows
 rows=[]
 for n in scans:
  for a in json.loads((root/n/'chosen.json').read_bytes()):
   if not a['reasons']:
    assert a['role']=='train' and n==a['scan'] and n in valid
    rows.append(a)
 cfg=dict(settings=cfgA,rows=rows,variant=variant,budget=budget,seed=20261218,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 sha=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 manifest=out/'manifest.json'
 if manifest.exists():assert json.loads(manifest.read_bytes())==cfg
 else:manifest.write_text(json.dumps(cfg,ensure_ascii=False))
 by={k:[i for i,a in enumerate(rows) if a['cat']==k] for k in ['面部','手部','连接处','衣物','一般']}
 print({k:len(v) for k,v in by.items()});assert all(by.values())
 rng=random.Random(20261218);plan=[];used=Counter()
 for block in range(math.ceil(budget/5)):
  order=[]
  for (cat,idx),num in zip(by.items(),[12,10,8,6,4]):
   for j in range(num):
    ix=min(idx,key=lambda i:(used[i],rng.random()));used[ix]+=1;order.append(ix)
  rng.shuffle(order);plan+=order
 torch.manual_seed(20261218);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 model.cuda().train();model.test=False
 for m in model.modules():
  if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
 ft=list(model.feature.parameters());ids=set(map(id,ft));rest=[p for p in model.parameters() if id(p) not in ids]
 opt=torch.optim.AdamW([dict(params=ft,lr=1e-6),dict(params=rest,lr=5e-6)],weight_decay=1e-4)
 last=out/'last.ckpt'
 def restore():
  st=torch.load(last,map_location='cpu',weights_only=True)
  assert st['sha']==sha
  model.load_state_dict(st['model'],strict=True);opt.load_state_dict(st['optimizer'])
  torch.set_rng_state(st['rng']);torch.cuda.set_rng_state(st['cuda_rng']);return st['step']
 start=restore() if last.exists() else 0
 prefetched=ahead(plan[start*8:])
 clock=time.monotonic();log(stage='running',step=start,items=len(rows))
 for step in range(start+1,budget+1):
  factor=.1+.9*step/300 if step<=300 else .1+.45*(1+math.cos(math.pi*(step-300)/(budget-300)))
  for g,lr in zip(opt.param_groups,[1e-6,5e-6]):g['lr']=lr*factor
  opt.zero_grad(set_to_none=True);total=0
  for j,i in enumerate(plan[(step-1)*8:step*8]):
   b=batch(i,next(prefetched));res=model(b['imgs'],b['proj_matrices'],b['depth_values'],b['depth'])
   if step==1 and j==0:
    with torch.no_grad():
     orig,_=compute_inverse_loss(model_options(),res['depth'],res['conf'],b['depth'],b['mask'],b['depth_values'],loss_rate=.9,iters=[1,3,3])
     torch.testing.assert_close(orig,weighted(res,b,True),rtol=1e-5,atol=1e-6)
     print('baseline loss parity',orig.item())
   loss=weighted(res,b)/8
   assert torch.isfinite(loss)
   loss.backward();total+=loss.item();del loss,b,res
  grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True));opt.step()
  if step%200==0 or step==budget or step==1:
   tmp=out/'last.tmp';torch.save(dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),sha=sha,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp);tmp.replace(last)
   if step%200==0 and not (out/f'step{step}.ckpt').exists():os.link(last,out/f'step{step}.ckpt')
   if step%600==0:(out/f'validate_{step}.ready').write_text(sha)
  log(stage='complete' if step==budget else 'running',step=step,loss=total,grad=grad,peakGB=torch.cuda.max_memory_allocated()/1e9,secPerStep=(time.monotonic()-clock)/(step-start),items=len(rows))
try:train()
except Exception as e:
 traceback.print_exc();log(stage='failed',reason=str(e)[:450]);raise
