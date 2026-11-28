"""Depth/mask-gated multiview projection, with labelled mesh-visibility fallback."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from core import *

def candidates(v,f,center,normals,c,mask,cos_min):
    uv,z=project(v,c);w,h=c['WH'];rt=np.asarray(c['cam_from_world']);camera=-rt[:,:3].T@rt[:,3]
    view=camera-center;cos=(normals*view).sum(1)/np.maximum(np.linalg.norm(view,axis=1),1e-20)
    vertex_ok=(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    ids=np.flatnonzero(vertex_ok[f].all(1)&(cos>cos_min))
    tri=uv[f[ids]];cp,cz=project(center[ids],c)
    samples=np.concatenate([tri,(tri+np.roll(tri,-1,axis=1))/2,cp[:,None,:]],axis=1)
    xy=np.floor(samples).astype(np.int64)
    good=mask[np.clip(xy[:,:,1],0,h-1),np.clip(xy[:,:,0],0,w-1)].all(1)
    ids=ids[good];tri=tri[good];cp=cp[good];cz=cz[good]
    d1=tri[:,1]-tri[:,0];d2=tri[:,2]-tri[:,0];area=abs(d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0])
    return ids,area,cp,cz

def smooth_labels(f,best,best_area,scores,rounds):
    # ponytail: fixed two-neighbor majority, no graph-cut dependency or parameter search.
    if not rounds:return best
    nv=int(f.max())+1;edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);owner=np.tile(np.arange(len(f),dtype=np.int32),3)
    keys=np.minimum(edges[:,0],edges[:,1]).astype(np.int64)*nv+np.maximum(edges[:,0],edges[:,1]);order=np.argsort(keys)
    same=keys[order[1:]]==keys[order[:-1]];pairs=np.column_stack([owner[order[:-1][same]],owner[order[1:][same]]])
    neighbor=np.full((len(f),3),-1,np.int32);slots=np.zeros(len(f),np.int8)
    for a,b in pairs:
        if slots[a]<3:neighbor[a,slots[a]]=b;slots[a]+=1
        if slots[b]<3:neighbor[b,slots[b]]=a;slots[b]+=1
    for _ in range(rounds):
        labels=best[np.maximum(neighbor,0)];labels[neighbor<0]=-1
        votes=np.stack([(labels==labels[:,i,None]).sum(1) for i in range(3)],axis=1);proposal=labels[np.arange(len(f)),votes.argmax(1)]
        ids=np.flatnonzero((proposal>=0)&(votes.max(1)>=2)&(proposal!=best));area=scores[proposal[ids],ids]
        ids=ids[(area>0)&(area>=.5*best_area[ids])];best[ids]=proposal[ids]
    return best

def run(job_path):
    job=load(job_path);out=Path(job['output']);model=out/'model';model.mkdir();(model/'textures').mkdir()
    cams=job['cameras'];opt=job['texture'];v,f=read_mesh(job['mesh']);validate_cameras(cams,job['images'],job['masks'])
    center=v[f].mean(1);normal=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    lengths=np.linalg.norm(normal,axis=1);normal/=np.maximum(lengths[:,None],1e-20)
    shape=(len(cams),len(f));scores=np.memmap(out/'strict_scores.tmp',mode='w+',dtype=np.float32,shape=shape)
    missing=np.memmap(out/'missing_scores.tmp',mode='w+',dtype=np.float32,shape=shape)
    scores[:]=0;missing[:]=0;best=np.full(len(f),-1,np.int32);best_area=np.zeros(len(f),np.float32)
    for j,c in enumerate(cams):
        with Image.open(Path(job['masks'])/(c['name']+'.png')) as im:
            mask=np.array(im.convert('L'))>127
        if opt['mask_erosion']>0:mask=binary_erosion(mask,iterations=opt['mask_erosion'])
        ids,area,cp,cz=candidates(v,f,center,normal,c,mask,opt['normal_cos_min'])
        path=Path(job['depth_dir'])/(c['name']+'.'+job['depth_suffix']+'.bin') if job.get('depth_dir') else None
        if path and path.is_file():observed,inside=sample_depth(cp,c,depth_map(path))
        else:observed=np.zeros(len(ids));inside=np.ones(len(ids),bool)
        valid=inside&np.isfinite(observed)&(observed>0)
        strict=valid&(abs(observed-cz)<=opt['depth_relative_tolerance']*cz)
        scores[j,ids[strict]]=area[strict];missing[j,ids[~valid]]=area[~valid]
        changed=strict&(area>best_area[ids]);at=ids[changed];best_area[at]=area[changed];best[at]=j
        print('贴图视角',j+1,'/',len(cams),'严格可用面',int(strict.sum()),flush=True)
    best=smooth_labels(f,best,best_area,scores,opt['seam_smoothing_rounds'])
    evidence=np.where(best>=0,1,0).astype(np.uint8);gray=np.flatnonzero(best<0)
    if len(gray) and opt['visibility_fallback']:
        offsets=[0];candidate_ids=[];areas=[]
        for row in missing:
            valid=np.flatnonzero(row[gray]>0);candidate_ids.extend(valid.tolist());areas.extend(row[gray[valid]].tolist());offsets.append(len(candidate_ids))
        camera_centers=np.array([-np.array(c['cam_from_world'])[:,:3].T@np.array(c['cam_from_world'])[:,3] for c in cams])
        np.savez_compressed(out/'visibility_inputs.npz',vertices=v,triangles=f,gray_global_ids=gray,centers=center[gray],
            candidate_ids=np.array(candidate_ids,np.int32),candidate_scores=np.array(areas,np.float32),offsets=offsets,camera_centers=camera_centers)
        command([job['blender'],'-b','-t',str(job['resources']['cpu_threads']),'--python',Path(__file__).with_name('visibility.py'),'--',out],
            out/'visibility.log',job['resources']['stage_timeout_seconds'],job['resources']['cpu_threads'],job['resources']['max_process_memory_gb'])
        fallback=np.load(out/'visibility_labels.npz')['view_label'];fill=fallback>=0;best[gray[fill]]=fallback[fill];evidence[gray[fill]]=2
    # Windows keeps mmap files locked while an iteration row still references them.
    if 'row' in locals():del row
    scores.flush();missing.flush();scores._mmap.close();missing._mmap.close()
    del scores,missing
    (out/'strict_scores.tmp').unlink();(out/'missing_scores.tmp').unlink()
    order=np.concatenate([np.flatnonzero(best==j) for j in range(len(cams))]+[np.flatnonzero(best<0)])
    source_support=np.ones(len(f),bool)
    if job.get('pointcloud'):
        p,_,_=read_points(job['pointcloud']);tree=cKDTree(p);nn=tree.query(p,k=2,workers=2)[0][:,1]
        positive=nn[nn>0];require(len(positive)>0,'源点云所有坐标重合。');nn[nn==0]=np.median(positive)
        d,near=tree.query(v,workers=2);dc,nc=tree.query(center,workers=2)
        source_support=(d<=3*nn[near])[f].all(1)&(dc<=3*nn[nc]);del tree,p
    np.savez_compressed(model/'face_provenance.npz',raw_poisson_face_index=order,source_distance_support=source_support[order],
        texture_evidence_level=evidence[order],texture_view_index=best[order])
    save(model/'cameras.json',cams)
    uv_offset=0;written=0
    with (model/'model.obj').open('w',encoding='ascii',newline='\n') as obj,(model/'model.mtl').open('w',encoding='ascii',newline='\n') as mtl:
        obj.write('# Estimated coordinates; not physically calibrated or print-certified\nmtllib model.mtl\n')
        np.savetxt(obj,v,fmt='v %.9g %.9g %.9g')
        for j,c in enumerate(cams):
            ids=np.flatnonzero(best==j)
            if not len(ids):continue
            name=f'view_{j:05d}'
            with Image.open(Path(job['images'])/c['name']) as image:
                image=image.convert('RGB');image.thumbnail((opt['max_size'],opt['max_size']),Image.Resampling.LANCZOS);image.save(model/'textures'/(name+'.png'))
            uv,_=project(v,c);uv=uv[f[ids]].reshape(-1,2)/np.array(c['WH']);uv[:,1]=1-uv[:,1]
            require(np.isfinite(uv).all() and uv.min()>=0 and uv.max()<=1,'UV 超出纹理范围。')
            np.savetxt(obj,uv,fmt='vt %.9g %.9g')
            mtl.write(f'newmtl {name}\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd textures/{name}.png\n\n')
            obj.write('usemtl '+name+'\n');vertices=f[ids]+1;tex=np.arange(uv_offset+1,uv_offset+len(ids)*3+1).reshape(-1,3)
            np.savetxt(obj,np.stack([vertices,tex],axis=2).reshape(-1,6),fmt='f %d/%d %d/%d %d/%d');uv_offset+=len(ids)*3;written+=len(ids)
        ids=np.flatnonzero(best<0);obj.write('usemtl unknown\n');np.savetxt(obj,f[ids]+1,fmt='f %d %d %d');written+=len(ids)
        mtl.write('newmtl unknown\nKd 0.45 0.45 0.45\nKs 0 0 0\nillum 1\n')
    require(written==len(f),'OBJ 面数不符。')
    # Independently re-read exported indices and UV projections, including fallback faces.
    from array import array
    xyz=array('d');texture_uv=array('d');triangles=array('i');material=None;samples=[];counts={}
    with (model/'model.obj').open() as src:
        for line in src:
            if line.startswith('v '):xyz.extend(map(float,line.split()[1:]))
            elif line.startswith('vt '):texture_uv.extend(map(float,line.split()[1:]))
            elif line.startswith('usemtl '):material=line.split()[1];counts[material]=0
            elif line.startswith('f '):
                t=line.split()[1:];vi=[int(a.split('/')[0])-1 for a in t];triangles.extend(vi)
                if material!='unknown' and counts[material]<8:samples.append((int(material.split('_')[1]),vi,[int(a.split('/')[1])-1 for a in t]))
                counts[material]+=1
    av=np.frombuffer(xyz,dtype=np.float64).reshape(-1,3);au=np.frombuffer(texture_uv,dtype=np.float64).reshape(-1,2);af=np.frombuffer(triangles,dtype=np.int32).reshape(-1,3)
    require(np.array_equal(af,f[order]) and np.max(abs(av-v))<1e-6,'OBJ 几何往返检查失败。')
    error=0.
    for j,vi,ti in samples:
        uv,_=project(av[vi],cams[j]);uv=uv/np.array(cams[j]['WH']);uv[:,1]=1-uv[:,1];error=max(error,float(abs(uv-au[ti]).max()))
    require(error<2e-6,'UV 投影往返检查失败。')
    save(out/'validation.json',dict(passed=True,vertices=len(v),triangles=len(f),sampled_UV_triangles=len(samples),UV_max_error=error,
        all_faces_and_winding_preserved=True,no_GT_alignment=True))
    edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1);_,counts=np.unique(edges[:,0].astype(np.int64)*len(v)+edges[:,1],return_counts=True)
    save(out/'geometry_report.json',dict(boundary_edges=int((counts==1).sum()),edges_with_more_than_two_faces=int((counts>2).sum()),
        zero_area_faces=int((lengths==0).sum()),faces_without_local_point_distance_support=int((~source_support).sum()),
        distance_support_is_not_independent_truth=True,self_intersection_wall_thickness_and_vertex_manifold_not_checked=True,print_certified=False))
    save(out/'texture_report.json',dict(vertices=len(v),triangles=len(f),strict_depth_faces=int((evidence==1).sum()),
        visibility_only_fallback_faces=int((evidence==2).sum()),gray_unknown_faces=int((evidence==0).sum()),
        colored_face_fraction=float((evidence>0).mean()),appearance_coverage_is_not_geometry_accuracy=True,
        color_correction=False,automatic_hole_depth_filling=False,source_geometry_changed=False))
    if job.get('blender') and job.get('preview', True):
        command([job['blender'],'-b','-t',str(job['resources']['cpu_threads']),'--python',Path(__file__).with_name('preview.py'),'--',out],
            out/'preview.log',600,job['resources']['cpu_threads'],job['resources']['max_process_memory_gb'])

if __name__=='__main__':run(sys.argv[1])
