"""Evaluate frozen official and fine-tuned MVSA weights on the 56 test scans."""
import argparse
import gc
import json
from pathlib import Path
import shutil

import torch

import train_mvsa_thuman as training


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    groups = training.protocol.splits(args.splits)
    result = json.loads((args.run/'result.json').read_text())
    if result['status'] != 'completed':
        raise RuntimeError('A verified final fine-tuned checkpoint is required')
    final = Path(result['checkpoint'])
    if training.protocol.sha(final) != result['sha256']:
        raise ValueError('Final checkpoint hash differs from completed training')
    manifest = json.loads((args.run/'manifest.json').read_text())
    if manifest['trainer_sha256'] != training.protocol.sha(training.__file__):
        raise ValueError('Trainer/evaluation helper changed after training')
    settings = json.loads(args.config.read_text())['mvs']['hero']
    if training.protocol.sha(settings['checkpoint']) != training.OFFICIAL_SHA:
        raise ValueError('Official comparison checkpoint changed')
    frozen = dict(split_sha256=training.protocol.SPLIT_SHA, fine_tuned_sha256=result['sha256'],
        official_sha256=training.OFFICIAL_SHA, evaluator_sha256=training.protocol.sha(__file__),
        trainer_sha256=manifest['trainer_sha256'], training_manifest_sha256=training.protocol.sha(args.run/'manifest.json'),
        policy='Frozen before opening test captures; paired official and fine-tuned weights; no test model selection',
        width_height=list(training.SIZE), source_views=4, reference_views=2016,
        depth_range=manifest['depth_range'], raster_pixel_center=.5,
        predictions='Unmasked camera-Z float32 numpy arrays; zlib compressed without loss',
        metric_policy='Foreground overall/inner5px contour/interior, scan-macro',
        test_used_for_training=False, pointr_outputs_used=False)
    path = args.output/'frozen_manifest.json'
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError('Frozen test configuration differs')
    training.protocol.json_save(path, frozen)
    completed = args.output/'result.json'
    if completed.exists():
        print('Frozen test evaluation already completed', flush=True)
        return
    if shutil.disk_usage(args.output).free < 14*2**30:
        raise RuntimeError('Need 14 GiB free for paired raw prediction outputs')
    training.seed_all()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    scores = {}
    for name, checkpoint in [('official', Path(settings['checkpoint'])), ('fine_tuned', final)]:
        folder = args.output/name
        folder.mkdir(exist_ok=True)
        metrics_path = folder/'metrics.json'
        if metrics_path.exists():
            scores[name] = json.loads(metrics_path.read_text())
            continue
        current_settings = dict(settings, checkpoint=str(checkpoint),
            checkpoint_sha256=training.protocol.sha(checkpoint))
        model, options, state = training.hero_training.load_model(current_settings, folder)
        del state
        data = training.Captures(args.captures, groups['test'], args.capture_receipt, options.matching_scale)
        if len(data.items) != 2016:
            raise ValueError('Expected exactly 2016 test reference views')
        scores[name] = training.evaluate(model, data, data.items, 'test_'+name,
            args.output, predictions=folder/'predictions')
        training.protocol.json_save(metrics_path, scores[name])
        del model, data
        gc.collect()
        torch.cuda.empty_cache()
    training.protocol.json_save(completed, dict(status='completed', frozen=frozen,
        official=scores['official'], fine_tuned=scores['fine_tuned'],
        relative_reduction_pct={key:100*(1-scores['fine_tuned']['overall'][key]/scores['official']['overall'][key])
            for key in ['absrel','contour_absrel','interior_absrel']}, test_used_for_model_selection=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['captures', 'splits', 'capture-receipt', 'config', 'run', 'output']:
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    try:
        main(args)
    except Exception:
        import traceback
        training.protocol.json_save(args.output/'FAILED.json', dict(traceback=traceback.format_exc()))
        raise
