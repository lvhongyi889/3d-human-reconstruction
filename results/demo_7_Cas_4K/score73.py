from pathlib import Path
import numpy as np,json,hashlib,io,zipfile,time,fcntl
import zstandard as zs
from PIL import Image
p=Path('blind73')
lock=open('score73.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
sha=lambda b:hashlib.sha256(b).hexdigest()
f=(p/'frozen.json').read_bytes();digest=sha(f)
assert digest==(p/'frozen.sha256').read_text().strip()==Path('allow73').read_text().strip()
doc=json.loads(f);sealed={a['id']:a for a in doc['rows']}
assert len(sealed)==10980 and doc['roi']==sha(Path('roi73.zip').read_bytes())
ns='0041 0165 0262 0326 0365'.split()
keys=[str(i) for i in range(0,12001,200)]
assert set(keys)==set(doc['models'])
roi=zipfile.ZipFile('roi73.zip')
def pred(n,i,key):
 id=f'{n}_{i:02}_{key}';a=sealed[id];b=(p/(id+'.zst')).read_bytes()
 assert sha(b)==a['digest'] and a['weight']==doc['models'][key]
 raw=zs.ZstdDecompressor().decompress(b)
 assert sha(raw)==a['raw']
 return np.frombuffer(raw,'<f4')
def keep(n,i):return np.unpackbits(np.frombuffer(roi.read(f'{n}_{i:02}'),'u1')).reshape(4096,3072).astype(bool)
def measures(e):
 return [len(e),float(np.mean(e,dtype='d')),float(np.quantile(e,.90)),float((e<=5).mean()*100),float((e<=10).mean()*100)]
scores={};examples={};calib={};subs={}
for n in ns:
 t=time.time()
 with zipfile.ZipFile(n+'gt12.zip') as gt:
  cal=calib[n]=json.loads(gt.read('cal.json'))
  assert cal['n']==n
  views=[];best={}
  for i in range(36):
   m=np.array(Image.open(io.BytesIO(gt.read(str(i)+'.png'))))
   z=np.frombuffer(gt.read(str(i)+'.bin'),'<f4')
   mask=keep(n,i);assert not np.any((m>0)&~mask)
   labels=m[mask];valid=np.flatnonzero(labels);labels=labels[valid]
   assert len(valid)==len(z) and np.all(z>0)
   views.append((valid,z,labels))
   for k in range(1,8):
    width=[0,480,416,448,480,480,448,448][k]
    g=(m==k).reshape(256,16,192,16).sum((1,3),dtype='i')
    if not g.any():continue
    a=width//16;b=np.pad(g,((1,0),(1,0))).cumsum(0).cumsum(1)
    d=b[a:,a:]+b[:-a,:-a]-b[:-a,a:]-b[a:,:-a]
    y,x=np.unravel_index(d.argmax(),d.shape)
    if d[y,x]>best.get(k,(0,))[0]:best[k]=(int(d[y,x]),i,int(x*16),int(y*16),width)
  examples[n]=best
  for key in keys:
   errors={k:[] for k in range(1,8)}
   for i,(valid,z,labels) in enumerate(views):
    e=np.abs(pred(n,i,key)[valid]*cal['factor']-z)*1000
    assert np.isfinite(e).all()
    for k in range(1,8):errors[k].append(e[labels==k])
   es={k:np.concatenate(v) for k,v in errors.items()}
   subs[n,key]={k:measures(es[k]) for k in es if len(es[k])}
   es[3]=np.concatenate([es[k] for k in (3,5,6,7)])
   scores[n,key]=[measures(es[k]) for k in range(1,5)]
   if int(key)%1000==0: print(n,key,round(time.time()-t,1),flush=True)
avg={k:np.mean([scores[n,k] for n in ns],axis=0)[:,1:] for k in keys}
rank=sorted(keys[1:],key=lambda k:(avg[k][:,0].mean(),-avg[k][:,2].mean(),int(k)))
winner=rank[0]
report=dict(digest=digest,winner=winner,ranking=rank,calibration=calib,examples=examples,averages={k:x.tolist() for k,x in avg.items()},people={n:{k:scores[n,k] for k in keys} for n in ns},subs={n:{k:subs[n,k] for k in keys} for n in ns})
with zipfile.ZipFile('result73.tmp','w',compression=zipfile.ZIP_DEFLATED) as res:
 res.writestr('scores.json',json.dumps(report,allow_nan=False))
 for n in ns:
  with zipfile.ZipFile(n+'gt12.zip') as gt:
   for k,(_,i,x,y,w) in examples[n].items():
    m=np.array(Image.open(io.BytesIO(gt.read(str(i)+'.png'))))
    sl=np.s_[y:y+w,x:x+w];reg=m[sl]==k
    z=np.zeros(m.shape,'f');z[m>0]=np.frombuffer(gt.read(str(i)+'.bin'),'<f4')
    data={'mask':reg,'gt':z[sl].copy()}
    for key in set(['0',winner,'12000']):
     arr=np.zeros_like(z);arr[keep(n,i)]=pred(n,i,key)*calib[n]['factor']
     data['d'+key]=arr[sl].copy()
    b=io.BytesIO();np.savez(b,**data);res.writestr(f'{n}_{k}.npz',b.getvalue())
Path('result73.tmp').replace('result73.zip')
print('COMPLETE',winner,sha(Path('result73.zip').read_bytes()),flush=True)
