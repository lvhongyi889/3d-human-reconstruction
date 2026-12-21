from pathlib import Path
import os,hashlib,json,csv,sys,time,fcntl,collections,shutil
def sha(b):return hashlib.sha256(b).hexdigest()
def read(f):return json.loads(f.read_bytes())
assert __debug__
lock=open('launch.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.set_inheritable(lock.fileno(),True)
T=Path('train')
def status(stage,**kw):
 b=Path('gate.tmp')
 b.write_text(json.dumps(dict(stage=stage,time=time.time(),**kw)))
 b.replace('gate.json')
def check():
 status('checking',checked=0)
 plan=read(Path('expected.json'))
 for k,h in plan['code'].items():assert sha((T/k).read_bytes())==h,k
 cfg=read(T/'formal_A.json')
 assert sha((T/'best.ckpt').read_bytes())==cfg['initial_sha256']
 assert sha((T/'full14.csv').read_bytes())==cfg['split_sha256']
 roster=[a['scan'] for a in csv.DictReader((T/'full14.csv').open())]
 ids=set(roster)
 scans=(T/'train_A_scans.txt').read_text(encoding='utf-8-sig').split()
 assert len(ids)==len(roster)==len(scans)==641 and ids==set(scans)==set(plan['scans'])
 assert {p.parent.name for p in Path('.').glob('????/ok')}==ids
 cats=collections.Counter()
 for i,n in enumerate(scans,1):
  p=Path(n)
  assert (p/'ok').read_text()==plan['scans'][n]['sha']
  files=read(p/'files.json')
  for k,h in files.items():assert sha((p/k).read_bytes())==h,(n,k)
  rows=read(p/'chosen.json')
  assert sha(json.dumps(rows,sort_keys=True).encode())==plan['scans'][n]['rows']
  assert rows and all(a['scan']==n and a['role']=='train' and not a['reasons'] and len(a['group'])==5 for a in rows)
  required={'chosen.json'}|{a['id']+'.sample.npz' for a in rows}|{'images/'+g['name'] for a in rows for g in a['group']}
  assert required==set(files)
  cats.update(a['cat'] for a in rows)
  if i%10==0:status('checking',checked=i)
 assert sum(cats.values())==plan['samples'] and set(cats)=={'面部','手部','连接处','衣物','一般'}
 assert shutil.disk_usage('.').free>5*2**30
 assert not (T/'formal_A'/'manifest.json').exists(),'existing experiment - review before resuming'
 status('passed',checked=len(ids),samples=sum(cats.values()),categories=cats)
 os.chdir(T)
 os.execv(sys.executable,[sys.executable,'-u','train_fast69.py'])
try:check()
except Exception as e:
 status('failed',reason=repr(e));raise
