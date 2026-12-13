"""Geometry-aware five-view crop planning using frozen RGB-derived labels."""
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time

import mediapipe as mp
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path(__file__).resolve().parent.parent/'cas_plan3_pilot'
WIDTH,HEIGHT=1536,2048
PW,PH=384,512
TAGS=('head','hand','junction','general')
WEIGHTS=ROOT/'checkpoints/demo_5_Cas_plus_best.ckpt'
CHECKSUM='49893746843d0150593cd652ebf0e1b1b1ce4621b5a2bdee29e892056326dcda'

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write(p,data):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    t.replace(p)

@lru_cache(maxsize=18)
def image(folder,name):
    with Image.open(folder/'images'/name) as im:
        return np.asarray(im.convert('RGB')).copy()

@lru_cache(maxsize=24)
def mask(folder,name):
    with Image.open(folder/'masks'/(name+'.png')) as im:
        return np.asarray(im)>127

def clip_origin(center):
    return np.clip(np.round(center-np.array([PW,PH])/2).astype(int),0,[WIDTH-PW,HEIGHT-PH])

def roi(annotator,folder,name):
    with Image.open(folder/'images'/name) as im:
        im.thumbnail((768,1024),Image.Resampling.LANCZOS)
        pixels=np.asarray(im.convert('RGB')).copy()
    output=annotator.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=pixels))
    m=mask(folder,name)
    y,x=np.nonzero(m[::4,::4])
    points=[('general',np.array([4*np.median(x),4*np.quantile(y,.62)]))]
    if not output.pose_landmarks:
        return points
    joints=output.pose_landmarks[0]
    def choose(indices):
        good=[joints[n] for n in indices if joints[n].visibility>=.40]
        if not good:
            return None
        return np.median(np.array([[j.x*WIDTH,j.y*HEIGHT] for j in good]),axis=0)
    head=choose(range(11))
    shoulder_l,shoulder_r=choose([11]),choose([12])
    if head is not None:
        points.append(('head',head+np.array([0,25])))
    if shoulder_l is not None and shoulder_r is not None:
        neck=(shoulder_l+shoulder_r)/2-np.array([0,27.5])
        points.append(('junction',neck))
    for ids,elbow in (([15,17,19,21],13),([16,18,20,22],14)):
        hand=choose(ids)
        inside=choose([elbow])
        if hand is not None:
            points.append(('hand',hand))
        if hand is not None and inside is not None:
            points.append(('junction',.35*hand+.65*inside))
    return points

class Camera:
    def __init__(self,data):
        self.k=np.array(data['K'],dtype=np.float64)
        self.pose=np.array(data['cam_from_world'],dtype=np.float64)
        self.rot,self.trans=self.pose[:,:3],self.pose[:,3]
        self.inv=np.linalg.inv(self.k)
    def project(self,world):
        cam=world@self.rot.T+self.trans
        uvz=cam@self.k.T
        return uvz[:,:2]/np.maximum(cam[:,2,None],1e-8),cam[:,2]
    def back(self,uv,z):
        rays=np.c_[uv,np.ones(len(uv))]@self.inv.T
        return (rays*z[:,None]-self.trans)@self.rot

def crop_plan(folder,ref,name_to_cam,sparse,covis,band,center,teacher,scan):
    main=name_to_cam[ref]
    xyref=clip_origin(center)
    pix,z=main.project(sparse)
    good=(z>0)&(np.abs(pix[:,0]-center[0])<120)&(np.abs(pix[:,1]-center[1])<165)
    if good.sum()<12:
        good=(z>0)&(pix[:,0]>=xyref[0])&(pix[:,0]<xyref[0]+PW)&(pix[:,1]>=xyref[1])&(pix[:,1]<xyref[1]+PH)
    lo,hi=band
    if good.sum()>=12:
        q=np.quantile(z[good],[.05,.95])
        radius=max(.02,.18*(q[1]-q[0]))
        lo,hi=max(band[0],float(q[0]-radius)),min(band[1],float(q[1]+radius))
        if hi<=lo:
            lo,hi=band
    anchors=np.array([center+[dx,dy] for dx in (-55,0,55) for dy in (-77.5,0,77.5)])
    probes=main.back(np.vstack((anchors,anchors)),np.repeat([lo,hi],len(anchors)))
    idx,d=teacher
    y,x=np.divmod(idx,WIDTH)
    local=(x>=xyref[0])&(x<xyref[0]+PW)&(y>=xyref[1])&(y<xyref[1]+PH)
    if local.sum()<256:
        return None
    x,y,d=x[local],y[local],d[local]
    world=main.back(np.c_[x+.5,y+.5],d)
    selected=[]
    for _,source in covis[:12]:
        c=name_to_cam[source]
        forecast,sz=c.project(probes)
        if (sz<=0).any():
            continue
        src_coord=clip_origin(np.median(forecast,axis=0))
        if np.max(np.abs(np.median(forecast,axis=0)-src_coord-[PW/2,PH/2]))>max(PW,PH)*.6:
            continue
        at,zz=c.project(world)
        pr=np.floor(at).astype(np.int32)
        good=(zz>0)&(pr[:,0]>=src_coord[0])&(pr[:,0]<src_coord[0]+PW)&(pr[:,1]>=src_coord[1])&(pr[:,1]<src_coord[1]+PH)
        bins=np.flatnonzero(good)
        good[bins]=mask(folder,source)[pr[bins,1],pr[bins,0]]
        if good.mean()>.33:
            selected.append((source,src_coord,good))
        if len(selected)==4:
            break
    if len(selected)!=4:
        return None
    support=np.sum([s[2] for s in selected],axis=0)
    keep=support>=2
    if keep.sum()<256:
        return None
    roi_valid=(np.abs(x-center[0])<=65)&(np.abs(y-center[1])<=82.5)&keep
    if roi_valid.sum()<45:
        return None
    patch=np.zeros((PH,PW),np.float32)
    patch[y[keep]-xyref[1],x[keep]-xyref[0]]=d[keep]
    if not all((patch[::stride,::stride]>0).any() for stride in (8,4,2)):
        return None
    group=[(ref,xyref)]+[(s,o) for s,o,_ in selected]
    rgb,proj=[],[]
    for n,(xx,yy) in group:
        a=image(folder,n)[yy:yy+PH,xx:xx+PW]
        assert a.shape==(PH,PW,3)
        rgb.append(np.ascontiguousarray(a.transpose(2,0,1)))
        camera=name_to_cam[n]
        matrix=np.zeros((2,4,4),np.float32)
        matrix[0]=np.eye(4)
        matrix[0,:3,:4]=camera.pose
        k=camera.k.copy()
        k[:2,2]-=[xx+.5,yy+.5]
        matrix[1,:3,:3]=k
        proj.append(matrix)
    denom=int(mask(folder,ref)[xyref[1]:xyref[1]+PH,xyref[0]:xyref[0]+PW].sum())
    return dict(scan=scan,view=ref,group=[dict(name=n,origin=[int(o[0]),int(o[1])]) for n,o in group],
                rgb=np.stack(rgb),proj=np.stack(proj),depth=patch,bounds=band,
                valid_fraction=float(keep.sum()/denom),roi_valid_pixels=int(roi_valid.sum()),valid_pixels=int(keep.sum()))

def collect(scans):
    rows=[]
    options=mp.tasks.vision.PoseLandmarkerOptions(
       base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'pose_landmarker.task')),
       running_mode=mp.tasks.vision.RunningMode.IMAGE,
       min_pose_detection_confidence=.35,min_pose_presence_confidence=.35)
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        for folder in scans:
            capture=read(folder/'capture.json')
            assert capture['resolution_wh']==[WIDTH,HEIGHT]
            name_to_cam={x['name']:Camera(x) for x in capture['cameras']}
            sparse=np.load(folder/'sfm_points.npy',allow_pickle=False)
            sources=read(folder/'covisibility.json')
            metadata=read(folder/'frozen.json')
            assert metadata['depth_type']=='camera_Z_COLMAP_PatchMatch_filtered' and metadata['registered_views']==36
            for ref in metadata['eligible_references']:
                with np.load(folder/'labels'/(ref+'.npz'),allow_pickle=False) as f:
                    targets=(f['indices'],f['depth'])
                unique={}
                for kind,center in roi(detector,folder,ref):
                    candidate=crop_plan(folder,ref,name_to_cam,sparse,sources[ref],capture['depth_bounds'],center,targets,folder.name)
                    if candidate is not None and (kind not in unique or candidate['roi_valid_pixels']>unique[kind]['roi_valid_pixels']):
                        unique[kind]=dict(candidate,tag=kind)
                rows.extend(unique.values())
                print('PATCH',folder.name,ref,sorted(unique),flush=True)
    return rows

