"""Construct immutable evaluation crops from a frozen scan archive."""
import io
import json
from zipfile import ZIP_STORED, ZipFile

from PIL import Image

def build_monitor(package, target):
    """Freeze one deterministic high-coverage patch per region for repeatable eval."""
    temporary=target.with_suffix('.partial')
    with ZipFile(package) as source, ZipFile(temporary,'w',ZIP_STORED) as compact:
        candidates=json.loads(source.read('patches.json'))
        rows=[]
        for category in ('head','hand','junction','general'):
            possible=[row for row in candidates if row['tag']==category]
            if not possible:
                continue
            original=max(possible,key=lambda row:(row['roi_valid_pixels'],row['valid_pixels'],row['view']))
            initials=[]
            for i,view in enumerate(original['group']):
                x,y=view['origin']
                name=f'{category}/{i}.png'
                with Image.open(io.BytesIO(source.read('images/'+view['name']))) as image:
                    crop=image.crop((x,y,x+384,y+512)).convert('RGB')
                    output=io.BytesIO()
                    crop.save(output,format='PNG',compress_level=3)
                compact.writestr(name,output.getvalue())
                initials.append(name)
            label=f'{category}/depth.npz'
            compact.writestr(label,source.read(original['depth_file']))
            rows.append(dict(original,depth_file=label,cropped_rgb=initials))
        assert rows
        compact.writestr('patches.json',json.dumps(rows))
    temporary.replace(target)


