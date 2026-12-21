import argparse,hashlib,torch,json
from pathlib import Path
from models.diffusion import CasDiffMVS
def model_options():
    return argparse.Namespace(numdepth_initial=48, numdepth=384, scale=[0., .125, .025],
        timesteps=[1000, 1000, 1000], sampling_timesteps=[0, 1, 1], ddim_eta=[0., 1., 1.],
        stage_iters=[1, 3, 3], cost_dim_stage=[4, 4, 4], CostNum=[0, 4, 4],
        hidden_dim=[0, 32, 20], context_dim=[32, 32, 16], unet_dim=[0, 16, 8],
        min_radius=.125, max_radius=8, conf_weight=.05)



ck=Path('best.ckpt')
assert hashlib.sha256(ck.read_bytes()).hexdigest()=='5ffbcbf8d90867288337fa6a8f340596d7e920a0e55eeaff2ce3cd8b744e981a'
state=torch.load(ck,map_location='cpu',weights_only=True)
assert state['update']==9600
model=CasDiffMVS(model_options(),test=False)
print(model.load_state_dict(state['model'],strict=True))
print(state['update'],sum(t.numel() for t in model.parameters()))
