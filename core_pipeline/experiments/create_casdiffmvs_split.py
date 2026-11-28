"""Reproduce the approved demo_2_Cas 441/56/56 scan split byte for byte."""
import argparse
import hashlib
import json
from pathlib import Path


SEED = 20261128
EXPECTED = dict(train='d1dde3c4eb7ca1f9636411b2a82a479a641737b37ecebdcf99b2e18a50a42c38',
                validation='3fdc2277b2bff57a11d8d5f5a533e79939d44fafba7beb0996985e3f20c567cb',
                test='0daee77cd39f52b6db172bd2d0a7b27ad62296d2d824081a1d269f9527fc0b6c')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    legacy = {'0000', '0013', '0018'}
    y = {f'{i:04d}' for i in range(526)}
    z = {f'{i:04d}' for i in range(526, 553)}
    def ranked(scans, cohort):
        return sorted(scans, key=lambda scan: hashlib.sha256(
            f'thuman21-without-part3-v2:{SEED}:{cohort}:{scan}'.encode('ascii')).hexdigest())
    yo, zo = ranked(y-legacy, 'native_y'), ranked(z, 'native_z')
    test = set(yo[:53]+zo[:3])
    validation = legacy | set(yo[53:103]+zo[3:6])
    train = (y | z)-test-validation
    groups = dict(train=sorted(train), validation=sorted(validation), test=sorted(test))
    assert [len(v) for v in groups.values()] == [441, 56, 56]
    assert train.isdisjoint(test) and train.isdisjoint(validation) and test.isdisjoint(validation)
    assert train | test | validation == {f'{i:04d}' for i in range(553)}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, scans in groups.items():
        # Preserve the original Windows-generated split bytes on every OS.
        payload=(json.dumps(scans, indent=2)+'\n').replace('\n', '\r\n').encode('utf-8')
        if hashlib.sha256(payload).hexdigest() != EXPECTED[name]:
            raise ValueError('Generated split differs from the approved experiment')
        target=args.output/(name+'.json')
        if target.exists() and target.read_bytes()!=payload:
            raise ValueError(f'Refusing to overwrite a different split: {target}')
        target.write_bytes(payload)
    print(json.dumps(dict(seed=SEED, scans={k:len(v) for k,v in groups.items()}, sha256=EXPECTED), indent=2))


if __name__=='__main__':
    main()
