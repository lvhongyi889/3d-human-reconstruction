import sys,threading,time,traceback,hashlib,csv,io,json,zipfile,concurrent.futures,msvcrt,os
from pathlib import Path
import numpy as np
P=Path('outputs/crop_trial/round4').resolve()
R='/root/autodl-tmp/cas4_round4_pilot/formal68'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(f):return json.loads(f.read_bytes())
def pack(n,r):
 out=io.BytesIO()
 rows=[a for a in read(r/'chosen.json') if not a['reasons']]
 assert rows and all(a['scan']==n and a['role']=='train' for a in rows)
 with zipfile.ZipFile(out,'w') as z:
  def put(k,b):z.writestr(zipfile.ZipInfo(k),b)
  put('chosen.json',json.dumps(rows,separators=(',',':')).encode())
  for k in sorted({g['name'] for a in rows for g in a['group']}):
   assert Path(k).name==k
   put('images/'+k,(r/'images'/k).read_bytes())
  for a in rows:
   k=a['id']+'.sample.npz'
   with np.load(r/k) as f:
    m=f['C']==1
    d=np.where(m,f['depth'],0)
    b=io.BytesIO();np.savez_compressed(b,depth=d,C=m)
    put(k,b.getvalue())
 return out.getvalue()
def execute(s,cmd,b=None):
 ch=s.get_transport().open_session(timeout=40);ch.settimeout(480)
 ch.exec_command('cd '+R+' && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && '+cmd)
 if b is not None:ch.sendall(b)
 ch.shutdown_write()
 out=ch.makefile('rb').read().decode();err=ch.makefile_stderr('rb').read().decode()
 rc=ch.recv_exit_status();ch.close()
 if rc:raise RuntimeError(str(rc)+' '+err[-700:]+out[-200:])
 return out.strip()
def main(connect):
 lock=open(P/'send68.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 L=P/'sent68';L.mkdir(exist_ok=True)
 log=open(P/'send68.log','a',encoding='utf8',buffering=1)
 def say(*a):print(time.strftime('%F %T'),*a,file=log,flush=True)
 ids={a['scan'] for a in csv.DictReader((P/'full14.csv').open())}
 assert len(ids)==641 and sha((P/'full14.csv').read_bytes())==read(P/'formal_A.json')['split_sha256']
 local=threading.local()
 def client():
  if not hasattr(local,'s') or not local.s.get_transport() or not local.s.get_transport().is_active():
   local.s=connect();local.s.get_transport().set_keepalive(15)
  return local.s
 remote=json.loads(execute(client(),"""/root/miniconda3/bin/python -c 'import json,pathlib;print(json.dumps({f.parent.name:f.read_text() for f in pathlib.Path(".").glob("????/ok")}))'"""))
 done={n for n in ids if (L/n).exists() and read(L/n)['sha']==remote.get(n)}
 from pack69 import pack as compact
 refs=read(P/'refs69.json')
 pack_slots=threading.Semaphore(3)
 say('resume',len(done))
 def send(n,r):
  start=time.time()
  with pack_slots:
   b=compact(n,r,refs)
   if n in remote and sha(b)!=remote[n]:
    b=pack(n,r)
    assert sha(b)==remote[n],n
  h=sha(b)
  for i in range(6):
   try:
    if remote.get(n)!=h:
     assert execute(client(),'/root/miniconda3/bin/python receive69.py '+n+' '+h,b)=='OK'
    (L/n).write_text(json.dumps(dict(sha=h,size=len(b),seconds=round(time.time()-start,1))))
    say('OK',n,len(b),round(time.time()-start,1));return
   except Exception as e:
    say('retry',n,repr(e))
    if hasattr(local,'s'):local.s.close()
    time.sleep(min(10*2**i,90))
  raise RuntimeError(n)
 pending={};later={}
 with concurrent.futures.ThreadPoolExecutor(6) as pool:
  while len(done)<641:
   for f in list(pending):
    if f.done():
     n=pending.pop(f)
     try:f.result();done.add(n)
     except Exception:say('error',n,traceback.format_exc());later[n]=time.time()+300
   if len(pending)<8:
    with (P/'round4_audit.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert len(rows)==641 and {a['scan'] for a in rows}==ids
    for a in rows:
     n=a['scan']
     if n not in done and n not in pending.values() and a['status']=='verified' and later.get(n,0)<time.time():
      pending[pool.submit(send,n,Path(a['directory']))]=n
      if len(pending)>=8:break
   if len(done)<641:time.sleep(2)
 while not read(P/'round4_progress.json')['complete']:time.sleep(10)
 say('all sent; final audit')
 import launch68
 launch68.start(connect,L,ids,say)
