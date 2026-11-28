"""Run identical fusion and meshing on the four predictions from the Hero ablation."""

import argparse
from pathlib import Path
import shutil
from statistics import mean
import tempfile

from benchmark_depth import build_sparse, load, run_backend, save, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--variants', nargs='+', choices=('baseline', 'A', 'B', 'C'),
                        default=('baseline', 'A', 'B', 'C'))
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / 'mesh_results'
    output.mkdir(exist_ok=True)
    scores = {}
    for scan in ('0000', '0013', '0018'):
        capture = load(root / 'captures' / scan / 'capture.json')
        with tempfile.TemporaryDirectory(prefix=f'abc-{scan}-', dir=root) as temporary:
            scratch = Path(temporary)
            inputs = scratch / 'inputs'
            inputs.mkdir()
            for folder in ('images', 'masks', 'gt_depth'):
                (inputs / folder).symlink_to(root / 'captures' / scan / folder, target_is_directory=True)
            (inputs / 'gt_surface.npz').symlink_to(root / 'surfaces' / f'{scan}.npz')
            sparse = build_sparse(inputs, capture)
            for variant in args.variants:
                result_path = output / f'{variant}_{scan}.json'
                if result_path.is_file():
                    result = load(result_path)
                else:
                    method = scratch / variant
                    attempt = method / 'attempt_01'
                    workspace = attempt / 'workspace'
                    stereo = workspace / 'stereo'
                    stereo.mkdir(parents=True)
                    (workspace / 'images').symlink_to(inputs / 'images', target_is_directory=True)
                    (workspace / 'sparse').symlink_to(sparse, target_is_directory=True)
                    prediction_root = root/'runs'/(variant+'/mesh_inputs' if variant != 'baseline' else 'baseline_mesh_inputs')
                    (attempt/'predictions').symlink_to(prediction_root/scan/'predictions', target_is_directory=True)
                    (stereo / 'fusion.cfg').write_text('\n'.join(capture['sources'])+'\n', encoding='ascii')
                    (stereo / 'patch-match.cfg').write_text(''.join(
                        f'{name}\n{", ".join(sources)}\n' for name, sources in capture['sources'].items()), encoding='ascii')
                    save(attempt/'depth_timing.json', {})
                    result = run_backend('hero', inputs, capture, sparse, method)
                    if result['mesh']:
                        mesh = output / f'{variant}_{scan}.ply'
                        shutil.copyfile(attempt/'mesh.ply', mesh)
                        if sha(mesh) != result['mesh_sha256']:
                            raise RuntimeError(f'Bad mesh copy for {variant}/{scan}')
                    save(result_path, result)
                    shutil.rmtree(method)
                scores.setdefault(variant, {})[scan] = result
    summary = {}
    for variant, scans in scores.items():
        valid = [row['mesh'] for row in scans.values() if row['mesh']]
        summary[variant] = dict(per_scan=scans, meshes=len(valid),
                               mean_fscore_005=mean(row['0.005']['fscore'] for row in valid) if valid else None,
                               mean_recall_005=mean(row['0.005']['recall'] for row in valid) if valid else None)
    filename = 'summary.json' if tuple(args.variants) == ('baseline', 'A', 'B', 'C') else f'summary_{"_".join(args.variants)}.json'
    save(output/filename, summary)


if __name__ == '__main__':
    main()
