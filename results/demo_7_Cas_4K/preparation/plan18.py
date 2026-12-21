from pathlib import Path
import numpy as np,cv2,json,sys
P=Path(__file__).resolve().parent
E=Path('E:/图像转3D/数据集')
R=E/'casdiffmvs_4k_pose_reuse_pilot_20261218'
def loadpng(f):return cv2.imdecode(np.fromfile(f,np.uint8),1)
def nm(i):return f'view_{i:03d}'
import csv,zipfile,io
from PIL import Image

F=E/'人体训练数据备份_4k';T=E/'人体训练数据备份_2k/server_data/packs'
D=E/'casdiffmvs_pilot6';D.mkdir(exist_ok=True)
O=P/'pilot6';O.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_bytes())
NS='0008 0062 0067 0109 0161 0271 0295 0311 0515 0037'.split()
def packs(n):
 role=read(F/'index'/(n+'.json'))['role']
 return [root/role/(n+'.zip') for root in [F/'packs',T]]

root=D
D=E/'cas4_full10';D.mkdir(exist_ok=True)

NS=sys.argv[1:] or ['0002','0011']

import time
cv2.setNumThreads(2)
sys.path.insert(0,str(P/'lib'))
import mediapipe as mp
M=mp.tasks.vision
base=lambda k:mp.tasks.BaseOptions(model_asset_buffer=(P/(k+'.task')).read_bytes())
facemodel=M.FaceLandmarker.create_from_options(M.FaceLandmarkerOptions(base_options=base('face'),min_face_detection_confidence=.12,min_face_presence_confidence=.22))
hand=M.HandLandmarker.create_from_options(M.HandLandmarkerOptions(base_options=base('hand'),num_hands=2,min_hand_detection_confidence=.28,min_hand_presence_confidence=.36))

cats=['面部','手部','连接处','衣物','一般']
tasks=[['正面']*6+['侧面']*4+['头侧','后脑'],['手指']*5+['手掌']*3+['手腕']*2,['腋下']*2+['颈部','臂躯','臂躯','腿间','腿间','膝部'],['上衣']*2+['裤褶','袖褶','弱纹理','弱纹理'],['胸背','大腿','小腿','足部']]
def read(p):return json.loads(p.read_bytes())
def jpg(n,i):return loadpng(r/f'{i}.jpg')
def origin(pt):return np.clip(np.rint(np.array(pt)/2)*2-[384,512],0,[2304,3072]).astype(int)
rows=[];manifest=[]

for n in NS:
 r=D/n
 while not ((r/'pose.json').exists() and (r/'proxy.ready').exists()):time.sleep(2)
 if (r/'plan.json').exists():continue
 pose=read(r/'pose.json');cam=read(r/'cam0.json')
 zs={nm(i):np.load(r/f'{i}proxy.npz')['d'].astype('f') for i in range(36)}
 candidates={}
 for i in range(36):
  if str(i) not in pose:continue
  J=np.array(pose[str(i)]);p=J[:,:2];vis=J[:,2]
  shoulder=p[11:13].mean(0);hip=p[23:25].mean(0);h=hip-shoulder
  front=(p[11,0]-p[12,0])/max(1,np.linalg.norm(h));width=abs(front)
  gray=cv2.cvtColor(jpg(n,i),cv2.COLOR_BGR2GRAY)
  z=zs[nm(i)]
  def push(tag,pt,score):
   if np.all(pt>[0,0]) and np.all(pt<[3072,4096]):
    u,v=np.rint(pt/8).astype(int)
    frac=(z[max(0,v-14):v+15,max(0,u-14):u+15]>0).mean()
    if frac>.07:candidates.setdefault(tag,[]).append((float(score+frac*.32),i,pt))
  face=np.mean(p[[0,2,5,7,8]],0)
  push('正面',face,front+.4*min(vis[2],vis[5]))
  push('侧面',face,-abs(front-.27)+.1*vis[0])
  push('头侧',face,-abs(front));push('后脑',face,-front)
  push('颈部',.62*shoulder+.38*p[9:11].mean(0),width)
  push('腿间',.68*hip+.32*p[25:27].mean(0),abs(p[25,0]-p[26,0])/max(1,h[1]))
  push('胸背',shoulder+.45*h,width)
  for j in range(2):
   sh,el,wr,th,kn,ank=p[[11+j,13+j,15+j,23+j,25+j,27+j]]
   tips=p[[17+j,19+j,21+j]].mean(0)
   score=vis[15+j]+vis[[17+j,19+j,21+j]].mean()+.25*np.linalg.norm(tips-wr)/150
   push('手指',tips,score);push('手掌',.7*tips+.3*wr,score);push('手腕',wr,score)
   push('腋下',sh+.17*h+.12*(el-sh),vis[13+j]+np.linalg.norm(el-hip)/1200)
   push('臂躯',.57*el+.43*(.55*sh+.45*th),vis[13+j]+np.linalg.norm(el-shoulder)/1300)
   push('膝部',kn,vis[25+j]+width*.1)
   push('大腿',.5*(th+kn),vis[25+j]+width*.2)
   push('小腿',.5*(kn+ank),vis[27+j]+width*.1)
   push('足部',.5*(ank+p[31+j]),vis[31+j]+abs(width-.3)*-.2)
   for tag,base in [('袖褶',.6*sh+.4*el),('上衣',shoulder+.7*h),('裤褶',th*.65+kn*.35),('弱纹理',th*.48+kn*.52)]:
    best=None
    for dx in [-96,0,96]:
     for dy in [-96,0,96]:
      pt=base+[dx,dy];x,y=np.rint(pt/4).astype(int)
      tile=gray[y-30:y+30,x-30:x+30]
      if tile.shape!=(60,60) or np.mean(tile==112)>.1:continue
      zz=z[y//2-15:y//2+15,x//2-15:x//2+15];good=zz>0
      if tag!='弱纹理' and good.mean()<.55:continue
      var=np.std(cv2.GaussianBlur(tile.astype(float),(0,0),2))
      if tag=='弱纹理':s=-var
      else:
       if np.ptp(np.percentile(zz[good],[5,95]))>.08:continue
       smooth=cv2.GaussianBlur(zz,(0,0),3)/np.maximum(cv2.GaussianBlur(good.astype(float),(0,0),3),1e-6)
       s=np.median(abs(zz[good]-smooth[good]))*1000+min(var,12)*.04
       if tag=='袖褶':s+=vis[13+j]
      if best is None or s>best[0]:best=(s,pt)
    if best:push(tag,best[1],best[0])


 G=[];used={};cache={}
 for rep in range(14):
  for cat,ts in zip(cats,tasks):
   for tag in dict.fromkeys(ts):
    if sum(q['target']==tag for q in G)>=ts.count(tag)*2+1:continue
    for score,i,pt in sorted(candidates.get(tag,[]),key=lambda a:-a[0]):
     if any(np.linalg.norm(pt-old)<260 for old in used.get((cat,i),[])):continue
     x,y=origin(pt);v=nm(i)+'.png';idx=len(G)
     if cat=='面部':
      J=np.array(pose[str(i)]);front=(J[11,0]-J[12,0])/max(1,np.linalg.norm(J[23:25,:2].mean(0)-J[11:13,:2].mean(0)))
      if tag=='正面' and front<.32 or tag=='后脑' and front>-.27 or tag=='侧面' and not .03<front<.54 or tag=='头侧' and abs(front)>.21:continue
     used.setdefault((cat,i),[]).append(pt)
     group=[dict(name=v,origin=[int(x),int(y)])]+[dict(name=o,origin=[int(x),int(y)]) for o in cam['sources'][v]]
     G.append(dict(scan=n,index=idx,slot=sum(tasks,[]).index(tag),category=cat,target=tag,point=pt.tolist(),group=group))
     break
 for g in sorted(G,key=lambda q:q['group'][0]['name']):
  i=g['slot'];id=str(g['index']);res={};v=g['group'][0]['name'];x,y=g['group'][0]['origin']
  if v not in cache:cache={v:loadpng(r/"images"/v)}
  im=cache[v][y:y+1024,x:x+768][:,:,::-1];t=np.array(g['point'])-[x,y]
  if i<11 or 12<=i<22:
   tag='face' if i<11 else 'hand';model=facemodel if i<11 else hand
   pts=[]
   for size,ang in ([(512,0),(640,-20),(640,20),(448,0),(768,0),(520,-40),(520,40)] if i<11 else [(448,0),(384,90),(512,-90),(448,180),(576,30),(384,-35),(640,0)]):
    A=cv2.getRotationMatrix2D(tuple(t.astype(float)),ang,512/size)
    A[:,2]+=np.array([256,256])-t
    pix=cv2.warpAffine(im,A,(512,512),borderValue=(112,112,112))
    for flip in [False,True]:
     out=model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(pix[:,::-1] if flip else pix)))
     possible=[]
     for l in getattr(out,tag+'_landmarks'):
      xy=np.array([[(1-p.x if flip else p.x)*512,p.y*512,1] for p in l])@cv2.invertAffineTransform(A).T
      dist=np.linalg.norm(np.median(xy,0)-t)
      if dist<190:possible.append((dist,xy))
     if possible:pts.append(min(possible,key=lambda a:a[0])[1])
   res['ensemble']=[p.round(2).tolist() for p in pts]
  (r/(id+'.det')).write_text(json.dumps(res))
 (r/'plan.json').write_text(json.dumps(G))
 print(n,len(G))


