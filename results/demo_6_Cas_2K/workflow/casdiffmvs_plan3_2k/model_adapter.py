"""CasDiffMVS model interface and 2K training batch assembly."""
from pathlib import Path
import sys
import numpy as np
import torch
from patch_geometry import PW,PH,ROOT
sys.path[:0]=[str(ROOT),str(ROOT/'upstream')]
from models.diffusion import CasDiffMVS
import original_trainer as base

def batch(row):
    images=torch.as_tensor(row['rgb'],device='cuda').float().div_(255)
    native=torch.as_tensor(row['proj'][None],device='cuda')
    target=torch.as_tensor(row['depth'][None],device='cuda')
    projection,depth,mask_ms={},{},{}
    for i,stride in enumerate((8,4,2,1),1):
        name=f'stage{i}'
        projection[name]=native.clone()
        projection[name][:,:,1,:2]/=stride
        depth[name]=target[:,::stride,::stride].contiguous()
        mask_ms[name]=depth[name]>0
    lo,hi=row['bounds']
    candidates=torch.as_tensor(np.linspace(1/hi,1/lo,384,dtype=np.float32)[None],device='cuda')
    return dict(imgs=[v[None] for v in images],proj_matrices=projection,
                depth=depth,mask=mask_ms,depth_values=candidates)

