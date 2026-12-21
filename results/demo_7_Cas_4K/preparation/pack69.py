from send68 import *
import cv2,zlib
cv2.setNumThreads(1)
def img69(b,rects):
 img=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
 x0=min(q[0] for q in rects);y0=min(q[1] for q in rects)
 x1=max(q[0]+q[2] for q in rects);y1=max(q[1]+q[3] for q in rects)
 masked=np.zeros((y1-y0,x1-x0,3),'u1')
 hashes=[]
 for x,y,w,h in rects:
  part=img[y:y+h,x:x+w]
  masked[y-y0:y-y0+h,x-x0:x-x0+w]=part
  hashes.append(sha(cv2.cvtColor(part,cv2.COLOR_BGR2RGB).tobytes()))
 ok,buf=cv2.imencode('.png',masked,[cv2.IMWRITE_PNG_COMPRESSION,2])
 assert ok
 return (buf.tobytes(),[hashes,x0,y0,img.shape[1],img.shape[0]]) if len(buf)<len(b) else (b,[hashes,0,0,img.shape[1],img.shape[0]])
def pack(n,r,refs={}):
 out=io.BytesIO()
 rows=[a for a in read(r/'chosen.json') if not a['reasons']]
 assert rows and all(a['scan']==n and a['role']=='train' for a in rows)
 meta={'refs':{},'rgb':{},'depth':{}}
 rects={}
 for a in rows:
  for g in a['group']:rects.setdefault(g['name'],[]).append((*g['origin'],a['width'],a['height']))
 with zipfile.ZipFile(out,'w') as z:
  def put(k,b):z.writestr(zipfile.ZipInfo(k),b)
  put('chosen.json',json.dumps(rows,separators=(',',':')).encode())
  for k,rc in sorted(rects.items()):
   assert Path(k).name==k
   b=(r/'images'/k).read_bytes()
   if refs.get(n,{}).get(k)==sha(b):meta['refs'][k]=sha(b)
   else:
    b,meta['rgb'][k]=img69(b,rc)
    put('images/'+k,b)
  for a in rows:
   k=a['id']+'.sample.npz'
   with np.load(r/k) as f:
    m=f['C']==1
    d=np.where(m,f['depth'],0)
    assert d.dtype==np.float32
    v=d.view('<u4')
    delta=np.diff(v,axis=1,prepend=np.zeros((len(v),1),dtype='<u4'))
    buf=delta.view('u1').reshape(-1,4).T.tobytes()+np.packbits(m).tobytes()
    put(k,zlib.compress(buf,2))
    meta['depth'][k]=sha(d.tobytes()+m.tobytes())
  put('meta.json',json.dumps(meta).encode())
 return out.getvalue()
