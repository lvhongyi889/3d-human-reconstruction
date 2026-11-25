"""Run inside Blender: first-hit ray visibility for missing-depth texture candidates."""
import sys,json,time
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

out=Path(sys.argv[sys.argv.index('--')+1]);a=np.load(out/'visibility_inputs.npz')
v=a['vertices'];f=a['triangles'];gray=a['gray_global_ids'];center=a['centers'];start=time.monotonic()
bvh=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
best=np.full(len(gray),-1,np.int32);score=np.zeros(len(gray),np.float32);casts=0
tolerance=1e-5*float(np.linalg.norm(np.ptp(v,axis=0)))
for j,camera in enumerate(a['camera_centers']):
    lo,hi=a['offsets'][j:j+2];ids=a['candidate_ids'][lo:hi];area=a['candidate_scores'][lo:hi];origin=Vector(camera)
    for k in np.flatnonzero(area>score[ids]):
        i=ids[k];delta=Vector(center[i])-origin;distance=delta.length
        if distance<=0:continue
        hit,normal,index,t=bvh.ray_cast(origin,delta/distance,distance+tolerance);casts+=1
        if hit is not None and abs(t-distance)<=tolerance:best[i]=j;score[i]=area[k]
np.savez_compressed(out/'visibility_labels.npz',view_label=best)
(out/'visibility_report.json').write_text(json.dumps(dict(raycasts=casts,filled_faces=int((best>=0).sum()),seconds=time.monotonic()-start,
    evidence='Visibility in reconstructed mesh only, not independent measured depth'),indent=2))
