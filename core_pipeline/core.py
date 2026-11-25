"""Shared I/O, native-process supervision, and COLMAP camera math."""
from pathlib import Path
import hashlib, json, os, re, subprocess, time, sys
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

for stream in (sys.stdout,sys.stderr):
    if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8')

def load(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(condition, message):
    if not condition:raise RuntimeError(message)

def read_points(path):
    data=PlyData.read(str(path))['vertex'].data
    require({'x','y','z','nx','ny','nz'}<=set(data.dtype.names),'点云 PLY 必须有 x/y/z/nx/ny/nz 法向。')
    p=np.column_stack([data[k] for k in ('x','y','z')]).astype(np.float32)
    n=np.column_stack([data[k] for k in ('nx','ny','nz')]).astype(np.float32)
    rgb=np.column_stack([data[k] for k in ('red','green','blue')]) if {'red','green','blue'}<=set(data.dtype.names) else np.full(p.shape,180,np.uint8)
    require(np.isfinite(p).all() and np.isfinite(n).all() and (np.linalg.norm(n,axis=1)>0).all(),'点云含非有限坐标或无效法向。')
    return p,n,rgb.astype(np.uint8)

def write_points(path,p,n,rgb):
    a=np.empty(len(p),dtype=[(k,'<f4') for k in ('x','y','z','nx','ny','nz')]+[(k,'u1') for k in ('red','green','blue')])
    for j,k in enumerate(('x','y','z')):a[k]=p[:,j]
    for j,k in enumerate(('nx','ny','nz')):a[k]=n[:,j]
    for j,k in enumerate(('red','green','blue')):a[k]=rgb[:,j]
    PlyData([PlyElement.describe(a,'vertex')],text=False,byte_order='<').write(str(path))

def read_mesh(path):
    d=PlyData.read(str(path));a=d['vertex'].data
    v=np.column_stack([a[k] for k in ('x','y','z')]).astype(np.float32)
    f=np.stack(d['face'].data['vertex_indices']).astype(np.int32)
    require(f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.min()>=0 and f.max()<len(v),'需要合法的三角面 PLY。')
    require(np.isfinite(v).all(),'网格坐标不是有限数。')
    return v,f

def depth_map(path):
    with Path(path).open('rb') as f:
        header=b''
        while header.count(b'&')<3:
            b=f.read(1);require(bool(b) and len(header)<128,'无效 COLMAP 深度头。');header+=b
        w,h,c=map(int,header[:-1].split(b'&'));a=np.fromfile(f,dtype='<f4')
    require(c==1 and a.size==w*h,'COLMAP 深度尺寸不符。')
    return a.reshape((w,h),order='F').T

def cameras_from_text(folder):
    """Accept undistorted PINHOLE/SIMPLE_PINHOLE COLMAP text models only."""
    camera={}
    for line in (Path(folder)/'cameras.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):continue
        t=line.split();cid=int(t[0]);model=t[1];w,h=map(int,t[2:4]);p=list(map(float,t[4:]))
        if model=='PINHOLE':fx,fy,cx,cy=p
        elif model=='SIMPLE_PINHOLE':fx,cx,cy=p;fy=fx
        else:raise RuntimeError(f'贴图需要去畸变相机，当前为 {model}。请使用 image_undistorter 输出。')
        camera[cid]=dict(K=[[fx,0,cx],[0,fy,cy],[0,0,1]],WH=[w,h])
    images=[]
    with (Path(folder)/'images.txt').open(encoding='utf-8') as src:
        while True:
            line=src.readline()
            if not line:break
            if not line.strip() or line.startswith('#'):continue
            t=line.strip().split(maxsplit=9);require(len(t)==10,'无效 images.txt 图像行。')
            qw,qx,qy,qz=map(float,t[1:5]);q=np.array([qw,qx,qy,qz]);q/=np.linalg.norm(q);qw,qx,qy,qz=q
            r=np.array([[1-2*qy*qy-2*qz*qz,2*qx*qy-2*qz*qw,2*qx*qz+2*qy*qw],
                [2*qx*qy+2*qz*qw,1-2*qx*qx-2*qz*qz,2*qy*qz-2*qx*qw],
                [2*qx*qz-2*qy*qw,2*qy*qz+2*qx*qw,1-2*qx*qx-2*qy*qy]])
            name=t[9];require(not Path(name).is_absolute() and '..' not in Path(name).parts and ':' not in name,'不安全的图像名。')
            images.append(dict(image_id=int(t[0]),name=name,**camera[int(t[8])],cam_from_world=np.c_[r,np.array(t[5:8],float)].tolist()))
            require(src.readline()!='','images.txt 缺少对应的二维点行。')
    return sorted(images,key=lambda c:c['image_id'])

def validate_cameras(cameras,images,masks):
    require(len(cameras)>=2 and len({c['name'] for c in cameras})==len(cameras),'至少需要两台不重复的相机/图像。')
    for c in cameras:
        name=Path(c['name']);require(not name.is_absolute() and '..' not in name.parts and ':' not in str(name),'不安全图像名。')
        k=np.array(c['K']);rt=np.array(c['cam_from_world']);wh=c['WH']
        require(k.shape==(3,3) and rt.shape==(3,4) and np.isfinite(k).all() and np.isfinite(rt).all(),'无效相机矩阵。')
        require(k[0,0]>0 and k[1,1]>0 and np.allclose(k[2],[0,0,1]),'无效内参。')
        require(np.allclose(rt[:,:3]@rt[:,:3].T,np.eye(3),atol=1e-4) and np.linalg.det(rt[:,:3])>0,'外参旋转不是合法的右手旋转。')
        with Image.open(Path(images)/name) as im:require(list(im.size)==wh,f'相机与图像尺寸不符：{name}')
        with Image.open(Path(masks)/(str(name)+'.png')) as im:require(list(im.size)==wh,f'相机与掩码尺寸不符：{name}')

def project(points,camera):
    rt=np.asarray(camera['cam_from_world'],np.float32);k=np.asarray(camera['K'],np.float32)
    camera_xyz=points@rt[:,:3].T+rt[:,3]
    uv=camera_xyz[:,:2]/np.maximum(camera_xyz[:,2,None],1e-20)*k.diagonal()[:2]+k[:2,2]
    return uv,camera_xyz[:,2]

def sample_depth(uv,camera,depth):
    h,w=depth.shape;wh=np.asarray(camera['WH'])
    xy=np.floor(uv*np.array([w,h])/wh+.5).astype(np.int64)
    inside=(uv[:,0]>=0)&(uv[:,0]<wh[0])&(uv[:,1]>=0)&(uv[:,1]<wh[1])&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    value=depth[np.clip(xy[:,1],0,h-1),np.clip(xy[:,0],0,w-1)]
    return value,inside

def command(args,log,timeout,threads=2,memory_gb=4):
    """No shell; hidden native windows; stop on timeout/RSS/low system memory."""
    import psutil
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True);start=time.monotonic();peak=0;stop=None
    if log.exists():
        archive=log.parent/'archive';archive.mkdir(exist_ok=True);stamp=str(time.time_ns())
        target=archive/(log.stem+'_'+stamp+log.suffix)
        require(target.resolve().parent==archive.resolve() and archive.resolve().parent==log.parent.resolve(),'日志归档路径越界。')
        log.rename(target)
        old_resource=log.with_suffix('.resource.json')
        if old_resource.exists():old_resource.rename(archive/(log.stem+'_'+stamp+'.resource.json'))
    env=os.environ.copy();env.update(OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),QT_QPA_PLATFORM='offscreen',PYTHONIOENCODING='utf-8',PYTHONUTF8='1')
    flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    with log.open('w',encoding='utf-8') as stream:
        proc=subprocess.Popen(list(map(str,args)),stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,creationflags=flags)
        while proc.poll() is None:
            try:
                process=psutil.Process(proc.pid);rss=sum(p.memory_info().rss for p in [process]+process.children(recursive=True) if p.is_running());peak=max(peak,rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            if time.monotonic()-start>timeout:stop='time_budget'
            if peak>memory_gb*2**30:stop='memory_budget'
            if psutil.virtual_memory().available<512*2**20:stop='low_system_memory'
            if stop:
                try:
                    for child in psutil.Process(proc.pid).children(recursive=True):child.terminate()
                except psutil.NoSuchProcess:pass
                proc.terminate();break
            time.sleep(.2)
        try:code=proc.wait(timeout=10)
        except subprocess.TimeoutExpired:proc.kill();code=proc.wait()
    result=dict(args=list(map(str,args)),exit_code=code,seconds=time.monotonic()-start,sampled_peak_RSS=peak,stop=stop)
    save(log.with_suffix('.resource.json'),result)
    require(code==0 and stop is None,f'命令失败：{args[0]}；原因 {stop or code}；日志 {log}')
    return result

def colmap_option(executable,cmd,choices):
    p=subprocess.run([str(executable),cmd,'-h'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    for name in choices:
        if re.search(r'--'+re.escape(name)+r'\b',p.stdout):return '--'+name
    raise RuntimeError(f'COLMAP {cmd} 不支持参数候选 {choices}。')
