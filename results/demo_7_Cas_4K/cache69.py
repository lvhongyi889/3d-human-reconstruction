import io,json,sys,time,fcntl,hashlib,os,shutil,concurrent.futures,traceback
from pathlib import Path
import zstandard as z
from PIL import Image
def sha(b):return hashlib.sha256(b).hexdigest()
def build(p):
 n=p.name
 rows=json.loads((p/'chosen.json').read_bytes())
 hashes=json.loads((p/'files.json').read_bytes())
 cache=Path('rgb69')/n;cache.mkdir(exist_ok=True,parents=True)
 requests={}
 parts={a['id']:[None]*5 for a in rows}
 for a in rows:
  for j,g in enumerate(a['group']):
   x,y=g['origin']
   requests.setdefault(g['name'],[]).append((a['id'],j,(x,y,x+a['width'],y+a['height'])))
 for k,req in requests.items():
  b=(p/'images'/k).read_bytes()
  assert sha(b)==hashes['images/'+k]
  with Image.open(io.BytesIO(b)) as im:
   for i,j,rect in req:parts[i][j]=im.crop(rect).convert('RGB').tobytes()
 result={}
 for i,items in parts.items():
  raw=b''.join(items)
  b=z.ZstdCompressor(level=3,write_checksum=True).compress(raw)
  f=cache/(i+'.zst')
  f.write_bytes(b)
  assert z.ZstdDecompressor().decompress(f.read_bytes())==raw
  result[i]=sha(b)
 (cache/'index.tmp').write_text(json.dumps(dict(token=(p/'ok').read_text(),hashes=result)))
 (cache/'index.tmp').replace(cache/'index.json')
 print(n,len(rows),sum(f.stat().st_size for f in cache.glob('*.zst')),flush=True)
if __name__=='__main__':
 lock=open('rgb69.lock','a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  scans=sorted(f.parent for f in Path('.').glob('????/ok'))
  todo=[p for p in scans if not (Path('rgb69')/p.name/'index.json').exists()]
  if not todo and len(scans)==641:break
  if shutil.disk_usage('.').free < (12*2**30+(641-len(scans))*115000000):break
  if not todo:time.sleep(8);continue
  with concurrent.futures.ThreadPoolExecutor(2) as pool:
   list(pool.map(build,todo[:4]))
