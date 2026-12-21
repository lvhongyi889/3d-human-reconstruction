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

import onnxruntime as ort,time
sys.path.insert(0,str(P/'lib'))
import mediapipe as mp
M=mp.tasks.vision
det=M.PoseLandmarker.create_from_options(M.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=(P/'pose.task').read_bytes()),min_pose_detection_confidence=.3))
opt=ort.SessionOptions();opt.intra_op_num_threads=4
ss=ort.InferenceSession(str(F/'pilot_assets/u2net_human_seg.onnx'),opt,providers=['CPUExecutionProvider'])
cv2.setNumThreads(2)
import os
for n in NS:
 start=time.time();r=D/n;r.mkdir(exist_ok=True)
 if (r/'pose.json').exists():continue
 (r/'cam0.json').write_bytes((r/'capture.json').read_bytes())
 for z,path in [(1,T/'train'/(n+'.zip'))]:
  with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as pack:
   (r/f'cam{z}.json').write_bytes(pack.read('capture.json'))
   patches=json.loads(pack.read('patches.json'))
   for i in range(36):
    name=nm(i)+'.png';h,w=(4096>>z,3072>>z);d=np.zeros((h,w),'f');fp=np.zeros_like(d,'uint8')
    for row in patches:
     if row['view']!=name:continue
     x,y=row['group'][0]['origin'];lo,hi=row['bounds']
     q=np.load(io.BytesIO(pack.read(row['depth_file'])))['q'];u,v=q.shape
     sl=np.s_[y:y+u,x:x+v];fp[sl]=1
     d[sl]=np.where(q>0,lo+(q.astype('f')-1)*(hi-lo)/65534,d[sl])
    np.savez_compressed(r/f'{i}z{z}.npz',d=d)
    if not z:(r/(nm(i)+'.png')).write_bytes(pack.read('images/'+name))
    if not z:np.save(r/f'{i}fp.npy',np.packbits(fp))
 poses={}
 for i in range(36):
  im=loadpng(r/'images'/(nm(i)+'.png'))[:,:,::-1];assert im.shape==(4096,3072,3)
  small=cv2.resize(im,(768,1024),interpolation=3)
  cv2.imencode('.jpg',small[:,:,::-1],[1,96])[1].tofile(r/f'{i}.jpg')
  out=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=small))
  if out.pose_landmarks:poses[i]=[[j.x*3072,j.y*4096,j.visibility] for j in out.pose_landmarks[0]]
 (r/'pose.json').write_text(json.dumps(poses))
 print(n,len(poses))

