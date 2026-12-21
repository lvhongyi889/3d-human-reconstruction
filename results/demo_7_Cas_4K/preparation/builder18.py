from pathlib import Path
import numpy as np,cv2,json,sys
P=Path(__file__).resolve().parent
D=Path('E:/图像转3D/数据集/cas4_full10');O=P;cv2.setNumThreads(2)
def loadpng(f):return cv2.imdecode(np.fromfile(f,np.uint8),1)
def nm(i):return f'view_{i:03d}'
read=lambda p:json.loads(p.read_bytes())
NS=sys.argv[1:]
cats=['面部','手部','连接处','衣物','一般']
tasks=[['正面']*6+['侧面']*4+['头侧','后脑'],['手指']*5+['手掌']*3+['手腕']*2,['腋下']*2+['颈部','臂躯','臂躯','腿间','腿间','膝部'],['上衣']*2+['裤褶','袖褶','弱纹理','弱纹理'],['胸背','大腿','小腿','足部']]

import time,itertools,os
from collections import Counter
def key(g):return str(g['index'])
def slot(g):return g['slot']
def cameras(c):
 return {v['name']:(np.array(v['K']),np.array(v['cam_from_world'])[:,:3],np.array(v['cam_from_world'])[:,3]) for v in c['cameras']}
def centers(c):return np.array([-c[v][1].T@c[v][2] for v in sorted(c)])
def align(X,Y):
 x=X-X.mean(0);y=Y-Y.mean(0)
 u,s,t=np.linalg.svd(x.T@y);Q=u@t;assert np.linalg.det(Q)>0
 f=s.sum()/(x*x).sum();T=Y.mean(0)-X.mean(0)@Q*f
 return f,Q,T,float(np.mean(np.linalg.norm(X@Q*f+T-Y,axis=1)))
parts=[[33,133,159,145,70,63,105,66,107],[362,263,386,374,336,296,334,293,300],[168,98,2,327,1,4,5,195,129,358],[61,40,37,0,267,270,291,321,314,17,84,91]]

def refine(rgb,mask,depth,seq,ens,method):
 k=np.ones((3,3),'uint8')
 M=mask.astype('uint8')
 if not M.any():return mask,mask,mask
 B,G,R=cv2.split(rgb.astype('i'))
 skin=(R>B+12)&(R>G-3)&(R>60)
 support=cv2.dilate(skin.astype('uint8'),k,iterations=5)>0
 lo=cv2.erode(np.where(depth>0,depth,10),k,iterations=2)
 hi=cv2.dilate(depth,k,iterations=2)
 stable=(depth>0)&(hi-lo<.005*depth)
 if seq<11:
  inside=cv2.erode(M,k,iterations=2 if seq>=6 else 1)>0
  clean=inside&support
  agree=np.zeros_like(M)
  for q in ens:
   a=np.zeros_like(M)
   for j in parts:cv2.fillConvexPoly(a,cv2.convexHull(q[j].astype('int32')),1)
   agree+=cv2.dilate(a,k,iterations=4)
  sure=(agree>=max(3,len(ens)*.65))&clean&stable
  if method=='project':sure[:]=False
 else:
  agree=np.zeros_like(M)
  for q in ens:
   p=q.astype('int32');a=np.zeros_like(M)
   th=int(np.clip(max(.28*np.linalg.norm(p[5]-p[17]),.22*np.linalg.norm(p[0]-p[9])),16,32))
   for j in range(1,21,4):
    cv2.polylines(a,[p[j:j+4]],False,1,th)
   agree+=a
  near=cv2.dilate((agree>=max(1,len(ens)*.32)).astype('uint8'),k,iterations=4)>0
  clean=mask&near&skin
  sure=(agree>=max(3,len(ens)*.65))&stable&clean
 mid=(cv2.erode(clean.astype('uint8'),k,iterations=2)>0)&~sure
 return clean,sure,mid

cv2.setNumThreads(2)
for n in NS:
 r=D/n
 while not (r/'plan.json').exists():time.sleep(2)
 if (r/'chosen.json').exists():continue
 start=time.time();G=read(r/'plan.json');cam=read(r/'cam0.json');cams=cameras(cam);old=cameras(read(r/'cam1.json'))
 scale,Q,offset,rms=align(centers(old),centers(cams));print(n,scale,rms)
 Z={}
 for i in range(36):
  z=np.load(r/'screened'/f'view_{i:03d}.npz')['depth']
  v=nm(i)+'.png';Z[v]=np.zeros_like(z);np.copyto(Z[v],z,where=z>0)
 def two(name,x,y):
  K,A,T=cams[name];k,a,t=old[name]
  source=np.load(r/f'{int(name[5:8])}z1.npz')['d']
  mn=cv2.erode(source,np.ones((3,3),'uint8'));mx=cv2.dilate(source,np.ones((3,3),'uint8'))
  safe=(mn>0)&((mx-mn)<=.005*source)
  # transform 4K reference rays to 2K camera, solve Z using two inverse warps
  H=(a@Q@A.T)/scale;B=t-a@Q@offset/scale-H@T
  yy,xx=np.mgrid[0:512,0:384].astype('f')
  ray=np.stack([xx*2+x+1,yy*2+y+1,np.ones_like(xx)],-1)@(H@np.linalg.inv(K)).T.astype('f')
  dep=np.ones_like(xx)
  for it in range(3):
   p=(ray*dep[:,:,None]+B.astype('f'))@k.T.astype('f');uv=(p[:,:,:2]/p[:,:,2:]-0.5).astype('f')
   z=cv2.remap(source,uv,None,1);new=((z-B[2])/ray[:,:,2]).astype('f')
   delta=abs(new-dep);dep=np.where(z>0,new,dep)
  ok=(cv2.remap(safe.astype('uint8'),uv,None,1)==1)&(delta<dep*.002)&(z>0)
  return np.where(ok,dep,0).astype('f')
 anchors=[]
 for g in G:
  if g['scan']!=n or slot(g)>=11:continue
  lm=json.loads((r/(key(g)+'.det')).read_bytes());ens=lm['ensemble']
  if len(ens)<6:continue
  q=g['group'][0];v=q['name'];K,A,T=cams[v]
  uv=np.array(ens[0])+q['origin'];ij=uv.astype(int).clip(0,[3071,4095]);z=Z[v][ij[:,1],ij[:,0]]
  anchors.append((v,(np.c_[uv,np.ones(len(z))]@np.linalg.inv(K).T*z[:,None]-T)@A,z>0))
 results=[];kept=Counter();limits=Counter(sum(tasks,[]));cache=''
 for g in G:
  if kept[g['target']]>=limits[g['target']]:continue
  id=key(g);seq=slot(g);ref=g['group'][0];name=ref['name'];x,y=ref['origin']

  i=int(name[5:8]);sl=np.s_[y:y+1024,x:x+768]
  fg=cv2.imdecode(np.fromfile(r/'masks'/name,np.uint8),0)[sl]>127
  footprint=np.ones_like(fg)
  a=two(name,x,y);b=Z[name][sl]
  k=np.ones((3,3),np.uint8)
  mn=cv2.erode(a,k);mx=cv2.dilate(a,k)
  safe=(mn>0)&((mx-mn)<=.005*a);safe[[0,-1],:]=False;safe[:,[0,-1]]=False
  pred=cv2.resize(a,(768,1024))
  lo=cv2.erode(np.where(b>0,b,1e6),k);hi=cv2.dilate(b,k)
  ok=(hi==0)|((lo>=pred*.997)&(hi<=pred*1.003))
  add=(b==0)&safe.repeat(2,0).repeat(2,1)&ok&fg


  tag=g['target'];id=key(g);lm=json.loads((r/(id+'.det')).read_bytes())
  if cache!=name:im=loadpng(r/'images'/name);cache=name
  rgb=im[sl]
  B,Gc,Rc=cv2.split(rgb.astype('i'))
  skin=(Rc>B+15)&(Rc>75)&(Rc>Gc)
  yy,xx=np.ogrid[:1024,:768]
  def disk(p,r):return (xx-p[0])**2+(yy-p[1])**2<r*r
  center=disk(np.array(g['point'])-[x,y],150)&fg
  c=np.full(b.shape,.25,'f');w=np.ones_like(c)
  risk=np.zeros_like(fg);mask=risk.copy();target=center.copy()
  def mark(m,q,u):
   c[m]=np.minimum(c[m],q);w[m]=np.maximum(w[m],u)
  edge=fg&(cv2.erode(fg.astype('uint8'),np.ones((9,9),'uint8'))==0)
  c[edge]=0
  if 22<=seq<30:
   mark(center,.1 if tag in ['颈部','臂躯'] else .25,1.5)
   if tag in ['腋下','臂躯','腿间']:risk|=center
  elif 30<=seq<36:
   blur=cv2.GaussianBlur(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),(9,9),2)
   grad=np.hypot(cv2.Sobel(blur,5,1,0),cv2.Sobel(blur,5,0,1))
   if tag=='弱纹理':c[center&~edge&(grad<15)]=.5
   else:mark(center&(grad>22)&(mn.repeat(2,0).repeat(2,1)>0)&(b>0),.25,1.5)
  def hull(ids,d=0):
   m=np.zeros(b.shape,'uint8')
   cv2.fillConvexPoly(m,cv2.convexHull(p[ids]),1)
   return cv2.dilate(m,k,iterations=d).astype(bool)&fg

  qc=[];ens=np.array(lm.get('ensemble',[]));method='pose';stats={}
  if seq<11:
   method='direct'
   if len(ens)>=4:lm['face']=ens[0]
   else:lm.pop('face',None)
  if 12<=seq<22:
   method='ensemble'
   if len(ens)<4:qc.append('unstable')
   if len(ens):
    med=np.median(ens,0);err=np.linalg.norm(ens-med,axis=2).mean(1)
    lm['hand']=np.median(ens[err<=np.percentile(err,65)],0)
    stats['spread']=float(np.median(err))
    if np.median(err)>18:qc.append('spread')
  if 'face' in lm:
   p=np.rint(lm['face']).astype('int32')
   oval=hull([10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109])
   f=np.logical_or.reduce([hull(j,4) for j in [[33,133,159,145,70,63,105,66,107],[362,263,386,374,336,296,334,293,300],[168,98,2,327,1,4,5,195,129,358],[61,40,37,0,267,270,291,321,314,17,84,91]]])&oval
   mark(oval,.1,1.5);mark(f,0,3)
   if seq<11:mask=f;target=f

  if 6<=seq<11:
   K,A,T=cams[name];votes=[]
   for v,X,valid in anchors:
    if v==name:continue
    uv=(X@A.T+T)@K.T;z=uv[:,2];ij=np.rint(uv[:,:2]/np.maximum(z[:,None],1e-5)-[x,y]).clip([-1,-1],[768,1024]).astype('i')
    zs=b[ij[:,1].clip(0,1023),ij[:,0].clip(0,767)]
    visible=valid&(zs>0)&(abs(zs-z)<.0045*z)
    m=np.zeros_like(b,'uint8');num=0
    for j in parts:
     pts0=ij[j][visible[j]]
     if len(pts0)<4:continue
     cv2.fillConvexPoly(m,cv2.convexHull(pts0),1);num+=1
    if num>=2:votes.append(cv2.dilate(m,k,iterations=7))
   stats['votes']=len(votes)
   if len(votes)>=2:
    proj=(np.sum(votes,0)>=max(2,len(votes)*.36))&fg&center
    if proj.sum()>1000:
     method='project' if not mask.any() else 'combined'
     mask=mask|proj;target=mask
   if not mask.any() or mask.sum()<1600:qc.append('face_area')
   if mask.any():
    if skin[mask].mean()<.48:qc.append('face_color')
    mark(mask,0,3)
  if seq<11:
   if method=='project' and stats['votes']<3:qc.append('few_votes')
   c[cv2.dilate(mask.astype('uint8'),k,iterations=9)>0]=0
   if not mask.any():c[center]=0
  if 'hand' in lm:
   p=np.rint(lm['hand']).astype('int32')
   z0=np.linalg.norm(p[5]-p[17]);th=int(np.clip(.25*z0,10,30))
   palm=hull([0,1,5,9,13,17],th//3);wrist=disk(p[0],th*1.6)&fg
   fingers=np.zeros_like(b,'uint8')
   for j in range(1,21,4):cv2.polylines(fingers,[p[j:j+4]],False,1,th)
   h=(fingers>0)&fg&skin

   if 12<=seq<22:
    th=int(np.clip(max(.32*z0,.25*np.linalg.norm(p[0]-p[9])),19,36))
    strokes=np.zeros_like(fingers)
    for j in range(1,21,4):
     cv2.polylines(strokes,[p[j:j+4]],False,1,th)
    area=(strokes>0)&fg
    color=skin&fg
    h=area&color
    if h.any():
     near=cv2.dilate(h.astype('uint8'),k,iterations=8)>0
     h|=near&color&~palm
    tips=sum(bool((h&disk(p[j],10)).sum()>60) for j in [4,8,12,16,20])
    stats.update(tips=tips,skin=float(h.sum()/max(1,area.sum())))
    if tips<4 or h.sum()<3500 or h.sum()<.57*area.sum():qc.append('finger_shape')
    risk|=area
    c[cv2.dilate(h.astype('uint8'),k,iterations=6).astype(bool)&~h]=0
   mark(wrist,.25,1.5);mark(palm,.2,1.5);mark(h,.1,3)
   risk|=h|palm|wrist
   mark(edge&risk,0,2)
   if 12<=seq<22:mask=h;target=h|palm|wrist
  if seq<11 and not mask.any():target=center
  K,A,T=cams[name]
  def pts(m,d):
   v,u=np.nonzero(m)
   return (np.c_[u+x+.5,v+y+.5,np.ones(len(v))]@np.linalg.inv(K).T*d[m,None]-T)@A
  def project(o,world):
   k1,a1,t1=cams[o];pr=(world@a1.T+t1)@k1.T;uv=pr[:,:2]/pr[:,2:]
   ij=uv.astype(int).clip(0,[3071,4095]);zs=Z[o][ij[:,1],ij[:,0]]
   return uv,pr[:,2],zs


  oldmask=mask.copy();oldw=w.copy()
  clean,sure,mid=refine(rgb,mask,b,seq,ens,method)
  if mask.any():
   w[mask]=1.0;w[clean]=1.5;w[mid]=2;w[sure]=3
   if clean.sum()<.55*mask.sum():qc.append('boundary')
   if seq<11 and (clean.sum()<1600 or np.ptp(np.where(clean)[0])<115):qc.append('face_extent')
   if 12<=seq<22 and (sure.sum()<.18*clean.sum() or clean.sum()<3000):qc.append('finger_core')
   mask=clean
  if not target.any():qc.append('empty')
  # Padded foreground, count missing reference depths as unsupported
  guard=(cv2.dilate(target.astype('uint8'),k,iterations=7)>0)&fg
  if 12<=seq<22 and 'hand' in lm:guard|=area
  validRef=(b>0)|(add&(c>0)&~risk)
  probe=guard&(xx%4==0)&(yy%4==0)
  estimate=np.where(b>0,b,np.where(validRef,pred,0))
  if seq<22:
   mx=cv2.dilate(estimate,k,iterations=6);mn=cv2.erode(np.where(estimate>0,estimate,10),k,iterations=6)
   available=(mx>0)&(mx-mn<.006*mx)&(mn<=mx)
   estimate=np.where((estimate==0)&available,(mx+mn)/2,estimate)
  def support(v,uv,z,zs):
   ok=(abs(zs-z)<.006*z)
   if seq<22:
    idx=zs==0
    ij=uv[idx].astype(int)
    nn=np.array([Z[v][(ij[:,1]+dv).clip(0,4095),(ij[:,0]+du).clip(0,3071)] for du,dv in [(0,3),(0,-3),(3,0),(-3,0),(0,6),(0,-6),(6,0),(-6,0)]])
    good=(abs(nn-z[idx])<.005*z[idx])
    ok[idx]=(good.sum(0)>=2)&((nn>0).sum(0)==good.sum(0))
   return ok
  world=pts(probe&(estimate>0),estimate)
  core=target&probe
  denom=max(1,int(core.sum()))
  select=target[probe&(estimate>0)]
  options={};origins={}
  for v,(ks,aa,tt) in cams.items():
   if v==name or aa[2]@A[2]<.54 or not len(world):continue
   uv,z,zs=project(v,world);org=np.clip(np.rint(np.median(uv,0)/2)*2-[384,512],0,[2304,3072]).astype(int)
   off=np.array([128,192]) if seq<22 else np.array([0,0])
   ok=((uv>=org+off+4)&(uv<org+[768,1024]-off-4)).all(1)&support(v,uv,z,zs)
   options[v]=ok[select].astype('uint8');origins[v]=org
  if len(options)>=4:
   def score(vs):
    count=sum(options[v] for v in vs)
    return min(.95,(count>=2).sum()/denom)*5+min(.80,(count>=3).sum()/denom)+(count>=3).sum()/denom*.08+count.sum()/denom*.01
   best=max(itertools.combinations(sorted(options,key=lambda v:-int(options[v].sum()))[:9],4),key=score)
   g['group']=[ref]+[dict(name=v,origin=origins[v].tolist()) for v in best]
  chk=add&risk&(c>0);nw=pts(chk,pred);cnt=np.zeros(len(nw))
  for o in g['group'][1:]:
   v=o['name'];uv,z,zs=project(v,nw);ks,aa,tt=cams[v]
   back=((np.c_[np.floor(uv)+.5,np.ones(len(z))]@np.linalg.inv(ks).T*zs[:,None]-tt)@aa@A.T+T)@K.T
   ij=np.array(np.nonzero(chk))[::-1].T+[x+.5,y+.5]
   cnt+=((uv>=0)&(uv<[3072,4096])).all(1)&(abs(zs-z)<.01*z)&(np.linalg.norm(back[:,:2]/np.maximum(back[:,2:],1e-9)-ij,axis=1)<=4)
  add[chk]=cnt>=2
  add&=c>0

  oldadd=add.copy();oldc=c.copy()
  if seq<12:
   # prohibit all head center, landmark halo and silhouette. Else require three sources
   prohibit=disk(np.array(g['point'])-[x,y],200)|(cv2.dilate(oldmask.astype('uint8'),k,iterations=24)>0)|(cv2.erode(fg.astype('uint8'),k,iterations=14)==0)
   candidate=add&~prohibit&footprint&(hi>0)&(lo>=pred*.9985)&(hi<=pred*1.0015)
   X=pts(candidate,pred);votes=np.zeros(len(X))
   for o in g['group'][1:]:
    uv,z,zs=project(o['name'],X)
    votes+=((uv>=0)&(uv<[3072,4096])).all(1)&(abs(zs-z)<.004*z)
   add=candidate.copy();add[candidate]=votes>=3;c[add]=np.minimum(c[add],.1)
  raw=(b>0)&fg;d=np.where(raw,b,np.where(add,pred,0)).astype('f')
  C=np.where(raw,1,np.where(add,c,0)).astype('f');w[~fg]=0

  estimate=np.where(d>0,d,estimate)
  select=target[probe&(estimate>0)]
  stats['estimated']=int((probe&(d==0)&(estimate>0)).sum())
  world=pts(probe&(estimate>0),estimate)
  choices={}
  for o in g['group'][1:]:
   v=o['name'];uv,z,zs=project(v,world);choices[v]=(uv,support(v,uv,z,zs))
  def test(W,H,shift):
   offset=np.array([(768-W)//2,(1024-H)//2])
   if shift and target.any():
    vv,uu=np.nonzero(target);offset=np.clip(np.rint([(uu.min()+uu.max()-W)/4,(vv.min()+vv.max()-H)/4])*2,0,offset*2).astype(int)
   l,t=offset;sl=np.s_[t:t+H,l:l+W];a=target[sl]
   count=np.zeros(len(world))
   group=[]
   for o in g['group']:
    v=o['name'];origin=np.array(o['origin'])+offset
    if v!=name:
     uv,ok=choices[v]
     if shift and len(uv):origin=np.clip(np.rint((np.median(uv,0)-[W/2,H/2])/2)*2,0,[3072-W,4096-H]).astype(int)
     count+=ok&((uv>=origin+4)&(uv<origin+[W,H]-4)).all(1)
    kk=cams[v][0].copy();kk[:2,2]-=origin
    group.append(dict(name=v,origin=origin.tolist(),K=kk.tolist()))
   guard2=float((count>=2).sum()/max(1,int(probe.sum())))
   guard3=float((count>=3).sum()/max(1,int(probe.sum())))
   count=count[select]
   v2=float((count>=2).sum()/denom) if len(count) else 0;v3=float((count>=3).sum()/denom) if len(count) else 0
   ratio=lambda m,s:float(m[s].mean()) if s.any() else 0
   cov=ratio(d[sl]>0,a);full=ratio(d[sl]>0,fg[sl])
   margin=24 if seq<12 else 32
   reasons=list(qc)
   if seq<22:
    if seq!=11 and not mask.any():reasons.append('mask')
    if a.sum()<target.sum()*.98 or a[margin:-margin,margin:-margin].sum()!=a.sum():reasons.append('edge')
    if v2<.95 or v3<(.85 if 12<=seq<22 else .8) or guard2<.85 or guard3<.68:reasons.append('sources')
    if cov<(.7 if seq<12 else .6):reasons.append('target')
   elif v2<.45 or v3<.25:reasons.append('sources')
   if fg[sl].mean()<.2 or full<.3:reasons.append('foreground')
   return dict(guard2=guard2,guard3=guard3,method=method,stats=stats,width=W,height=H,offset=offset.tolist(),group=group,v2=v2,v3=v3,cov=cov,full=full,reasons=reasons)
  trials=[]
  if seq<22:
   trials.append(test(512,640,False))
   if trials[-1]['reasons']:trials.append(test(512,640,True))
  if not trials or trials[-1]['reasons']:trials.append(test(768,1024,True))

  final=trials[-1];final.update(id=id,scan=n,tag=tag,cat=g['category'],ntrial=len(trials),ref=[x,y],align=rms)
  results.append(final)
  if final['reasons']:continue
  kept[tag]+=1
  l,t=final['offset'];W,H=final['width'],final['height'];cut=np.s_[t:t+H,l:l+W]
  # paired pre-refinement labels on the same selected reference and sources
  prevC=np.where(raw,1,np.where(oldadd,oldc,0)).astype('f')
  final['bounds']=cam['depth_bounds']
  final['role']='train'
  for o in final['group']:o['cam_from_world']=next(v['cam_from_world'] for v in cam['cameras'] if v['name']==o['name'])
  np.savez_compressed(r/(id+'.sample.npz'),depth=d[cut],C=C[cut],R=w[cut],oldC=prevC[cut],oldR=oldw[cut],oldmask=oldmask[cut],mask=mask[cut],target=target[cut],fg=fg[cut],fp=footprint[cut],before=np.where(oldadd,pred,d)[cut])
  print(n,id,tag,flush=True)
 (r/'chosen.json').write_text(json.dumps(results))
 print(n,kept,time.time()-start)
 Z.clear()


