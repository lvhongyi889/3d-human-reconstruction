"""Foreground-gated point support and robust RGB sampling; no GT or brightness deletion."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from pathlib import Path
import sys,warnings,shutil
import numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image
from core import *

def refine_uniform_background(image,mask,options):
    """Opt-in only: matching white clothes cannot be separated from a white background."""
    if not options['enabled']:return mask,dict(enabled=False)
    a=np.asarray(image.convert('RGB'));border=int(options['border_pixels'])
    require(min(a.shape[:2])>=2*border,'图像太小，无法估计背景边缘。')
    pixels=np.concatenate([a[:border].reshape(-1,3),a[-border:].reshape(-1,3),a[:,:border].reshape(-1,3),a[:,-border:].reshape(-1,3)])
    background=np.median(pixels,axis=0);error=np.abs(pixels.astype(float)-background).max(1)
    p95=float(np.quantile(error,.95))
    require(p95<=options['max_border_deviation'],'背景边缘不均匀或被人物占据；关闭 uniform_background 或另行准备掩码，不自动调整阈值。')
    refined=mask&(np.abs(a.astype(np.int16)-background.astype(np.int16)).max(2)>options['color_tolerance'])
    require(refined.any(),'背景修正后无前景；检查白衣物与背景是否不可区分。')
    return refined,dict(enabled=True,background_RGB=background.tolist(),border_P95=p95,
        excluded_background_pixels=int((mask&~refined).sum()),assumption='Verified uniform border; same-color clothing may be excluded')

def process(job):
    out=Path(job['output']);p,n,rgb=read_points(job['pointcloud']);cams=job['cameras'];options=job['point_colors']
    if not job.get('depth_dir'):
        shutil.copyfile(job['pointcloud'],out/'points.ply')
        save(out/'color_report.json',dict(applied=False,reason='No depth directory; RGB evidence cannot be verified',coordinates_normals_unchanged=True))
        return
    values=np.zeros((len(cams),len(p),3),np.uint8) if options['enabled'] else None
    valid=np.zeros((len(cams),len(p)),bool);facing=np.zeros_like(valid) if options['enabled'] else None
    for j,c in enumerate(cams):
        uv,z=project(p,c);w,h=c['WH'];xy=np.floor(uv).astype(np.int64)
        depth=Path(job['depth_dir'])/(c['name']+'.'+job['depth_suffix']+'.bin')
        require(depth.is_file(),f'缺少深度：{depth.name}')
        observed,inside=sample_depth(uv,c,depth_map(depth))
        with Image.open(Path(job['masks'])/(c['name']+'.png')) as im:mask=np.array(im)>127
        interior=distance_transform_edt(mask)>=job['mask_interior_pixels'] if job['mask_interior_pixels'] else mask
        good=inside&(z>0)&interior[np.clip(xy[:,1],0,h-1),np.clip(xy[:,0],0,w-1)]&np.isfinite(observed)&(observed>0)&(abs(observed-z)<=job['depth_relative_tolerance']*z)
        valid[j]=good
        if values is not None:
            rt=np.array(c['cam_from_world']);center=-rt[:,:3].T@rt[:,3];direction=center-p
            cosine=(n*direction).sum(1)/np.maximum(np.linalg.norm(n,axis=1)*np.linalg.norm(direction,axis=1),1e-15)
            facing[j]=good&(cosine>options['normal_cos_min'])
            with Image.open(Path(job['images'])/c['name']) as image:a=np.array(image.convert('RGB'))
            values[j]=a[np.clip(xy[:,1],0,h-1),np.clip(xy[:,0],0,w-1)]
    support=valid.sum(0);keep=support>=job['min_different_views']
    np.savez_compressed(out/'point_support.npz',different_image_support=support.astype(np.uint16),kept=keep)
    save(out/'fusion_report.json',dict(raw_points=len(p),kept_points=int(keep.sum()),minimum_different_views=job['min_different_views'],
        internal_consistency_only=True,raw_points_and_rejected_points_preserved=True))
    require(keep.sum()>=job['min_points'],'前景／深度检查后点数不足，不自动降低条件。')
    corrected=rgb.copy();changed=np.zeros(len(p),bool)
    if values is not None:
        count=facing.sum(0);selected=valid.copy();preferred=count>=options['min_views'];selected[:,preferred]=facing[:,preferred]
        median=np.zeros_like(rgb);mad=np.zeros(len(p),np.float32)
        for begin in range(0,len(p),10000):
            end=min(begin+10000,len(p));a=values[:,begin:end].astype(np.float32);a[~selected[:,begin:end]]=np.nan
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning);m=np.nanmedian(a,axis=0);spread=np.nanmedian(abs(a-m),axis=0).max(1)
            median[begin:end]=np.nan_to_num(m).clip(0,255).astype(np.uint8);mad[begin:end]=np.nan_to_num(spread,nan=255)
        changed=keep&(selected.sum(0)>=options['min_views'])&(mad<=options['max_MAD'])&(abs(rgb.astype(float)-median.astype(float)).max(1)>options['min_residual'])
        corrected[changed]=median[changed]
        np.savez_compressed(out/'point_color_provenance.npz',original_point_index=np.flatnonzero(keep),original_rgb=rgb,
            median_rgb=median,RGB_MAD_max=mad,RGB_changed=changed,selected_view_valid=selected,
            selected_color_view_count=selected.sum(0),color_facing_support=count)
    write_points(out/'points.ply',p[keep],n[keep],corrected[keep])
    write_points(out/'excluded_points.ply',p[~keep],n[~keep],rgb[~keep])
    p2,n2,c2=read_points(out/'points.ply')
    require(np.array_equal(p[keep],p2) and np.array_equal(n[keep],n2),'保留点的位置／法向发生变化。')
    save(out/'color_report.json',dict(applied=options['enabled'],input_points=len(p),kept_points=int(keep.sum()),
        recolored_points=int(changed.sum()),excluded_points=int((~keep).sum()),kept_coordinates_normals_unchanged=True,
        no_brightness_based_point_deletion=True,color_evidence_is_internal_not_independent_accuracy=True))

if __name__=='__main__':process(load(sys.argv[1]))
