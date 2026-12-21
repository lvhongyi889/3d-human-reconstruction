import sys,json,os,hashlib,shutil,io,zipfile,csv,fcntl
from pathlib import Path
from PIL import Image
import numpy as np,zlib
def expand(z,k,meta,n,rows):
 if k=='chosen.json':return z.read(k)
 if k.startswith('images/'):
  name=k.split('/')[1]
  if name in meta['refs']:
   b=(Path('../queue')/n/n/k).read_bytes()
   assert sha(b)==meta['refs'][name]
   return b
  checks,x0,y0,w,h=meta['rgb'][name]
  part=Image.open(io.BytesIO(z.read(k)))
  assert part.mode=='RGB'
  full=Image.new('RGB',(w,h))
  full.paste(part,(x0,y0))
  b=io.BytesIO();full.save(b,format='PNG',compress_level=1)
  return b.getvalue()
 a=next(a for a in rows if k==a['id']+'.sample.npz')
 w,h=a['width'],a['height'];size=w*h
 raw=zlib.decompress(z.read(k))
 delta=np.frombuffer(raw,dtype='u1',count=size*4).reshape(4,-1).T.copy().view('<u4').reshape(h,w)
 d=np.cumsum(delta,axis=1,dtype='<u4').view('<f4')
 m=np.unpackbits(np.frombuffer(raw,dtype='u1',offset=size*4),count=size).reshape(h,w).astype(bool)
 assert sha(d.tobytes()+m.tobytes())==meta['depth'][k]
 out=io.BytesIO();np.savez_compressed(out,depth=d,C=m)
 return out.getvalue()
def sha(b):return hashlib.sha256(b).hexdigest()
def check(n,h):
 assert n in {r['scan'] for r in csv.DictReader(open('train/full14.csv'))}
 lock=open(n+'.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
 r=Path(n)
 if (r/'ok').exists():
  assert (r/'ok').read_text()==h
  return
 t=Path(n+'.partial')
 t.mkdir(exist_ok=True)
 data=sys.stdin.buffer.read()
 assert sha(data)==h,'transfer hash'
 files={}
 with zipfile.ZipFile(io.BytesIO(data)) as z:
  rows=json.loads(z.read('chosen.json'))
  assert rows
  meta=json.loads(z.read('meta.json'))
  def unpack(k):
   assert '..' not in k and not k.startswith('/')
   b=expand(z,k,meta,n,rows);files[k]=sha(b)
   f=t/k;f.parent.mkdir(exist_ok=True);f.write_bytes(b)
   return b
  unpack('chosen.json')
  dims={}
  for a in rows:
   assert not a['reasons'] and a['scan']==n and a['role']=='train' and len(a['group'])==5
   w,hgt=a['width'],a['height']
   assert a['bounds'][1]>a['bounds'][0]>0
   for g in a['group']:
    k='images/'+g['name']
    if k not in dims:
     with Image.open(io.BytesIO(unpack(k))) as im:
      im.load();dims[k]=im.size
      if g['name'] in meta['rgb']:
       checks=[]
       for row in rows:
        for obj in row['group']:
         if obj['name']==g['name']:
          u,v=obj['origin']
          checks.append(sha(im.crop((u,v,u+row['width'],v+row['height'])).convert('RGB').tobytes()))
       assert checks==meta['rgb'][g['name']][0],k
    x,y=g['origin']
    assert x>=0 and y>=0 and x+w<=dims[k][0] and y+hgt<=dims[k][1],(n,k,x,y,w,hgt,dims[k])
    assert np.isfinite(g['K']).all() and np.isfinite(g['cam_from_world']).all()
   with np.load(io.BytesIO(unpack(a['id']+'.sample.npz'))) as f:
    d=np.where(f['C']==1,f['depth'],0).astype('f')
    assert d.shape==(hgt,w) and np.isfinite(d).all() and (d>=0).all() and (d[::8,::8]>0).any()
 (t/'files.json').write_text(json.dumps(files))
 (t/'ok').write_text(h)
 t.rename(r)
if __name__=='__main__':
 check(*sys.argv[1:]);print('OK')
