from pathlib import Path
import numpy as np, json,ast
p=Path(__file__).parent
tree=ast.parse((p/'train_formal_A.py').read_text(encoding='utf-8-sig'))
exec(compile(ast.Module([next(a for a in tree.body if getattr(a,'name','')=='pure4k')],type_ignores=[]),'pure','exec'))
import sys
r=Path('E:/图像转3D/数据集/cas4_full10')/sys.argv[1]
samples=fill=raw=0
for a in json.loads((r/'chosen.json').read_bytes()):
 if a['reasons']:continue
 g=a['group'][0];x,y=g['origin'];w,h=a['width'],a['height']
 with np.load(r/'screened'/(g['name'][:-4]+'.npz')) as f:z=f['depth'][y:y+h,x:x+w]
 with np.load(r/(a['id']+'.sample.npz')) as f:
  d,c,v=pure4k(f)
  assert np.all(v==1) and np.all(c==(d>0))
  assert np.array_equal(d[d>0],z[d>0])
  fill+=int(((f['C']>0)&(f['C']<1)).sum())
  raw+=int((d>0).sum());samples+=1
print(samples,raw,fill)


