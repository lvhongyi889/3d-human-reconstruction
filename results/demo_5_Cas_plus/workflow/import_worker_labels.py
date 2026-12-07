"""Verify a worker's prepared scan against the primary RGB input and publish it atomically."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

from prepare_pseudo import sha

ROOT = Path(__file__).resolve().parent


def receive(scan):
    assignment = json.loads((ROOT/'distributed_assignment.json').read_text())
    if scan not in assignment['worker']:
        raise ValueError(f'Scan is outside the worker assignment: {scan}')
    bundle = ROOT/'worker_incoming'/f'{scan}.zip'
    dest = ROOT/'prepared'/scan
    with ZipFile(bundle) as zipped:
        receipt_bytes = zipped.read('frozen.json')
        receipt = json.loads(receipt_bytes)
        assert receipt['scan']==scan and receipt['registered_views']==36
        assert receipt['depth_type']=='camera_Z_COLMAP_PatchMatch_filtered'
        assert receipt['resolution_wh']==[768,1024] and receipt['colmap_version']=='4.2.1'
        assert receipt['rembg_model_sha256']==sha(ROOT/'mask_models/u2net_human_seg.onnx')
        assert receipt['reprojection_limit_px']==1. and receipt['relative_depth_limit']==.01
        assert receipt['camera_support_including_reference']==3
        with ZipFile(ROOT/'rgb_inbox'/f'{scan}.zip') as original:
            assert original.read('render_receipt.json')==zipped.read('render_receipt.json')
        expected = receipt['hashes']
        assert len(zipped.infolist())==len(expected)+1
        assert set(zipped.namelist())==set(expected)|{'frozen.json'}
        assert set(receipt['eligible_references']) | set(receipt['rejected_references']) == {
            f'view_{i:03d}.png' for i in range(36)}
        if dest.exists():
            assert (dest/'frozen.json').read_bytes()==receipt_bytes
        else:
            with tempfile.TemporaryDirectory(prefix='worker-import-',dir=ROOT/'scratch') as tmp:
                stage = Path(tmp)/scan
                stage.mkdir()
                for name,digest in expected.items():
                    path = stage/name
                    assert path.resolve().is_relative_to(stage)
                    data=zipped.read(name)
                    assert hashlib.sha256(data).hexdigest()==digest,name
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(data)
                (stage/'frozen.json').write_bytes(receipt_bytes)
                stage.rename(dest)
    bundle.unlink()
    print(f'Accepted worker labels for {scan}',flush=True)


if __name__=='__main__':
    receive(sys.argv[1])
