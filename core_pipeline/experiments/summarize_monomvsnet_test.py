"""Render the verified MonoMVSNet training and independent test results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--release', type=Path, default=ROOT / 'results/demo_4_MonoMVSNet')
parser.add_argument('--output', type=Path, default=ROOT / 'outputs/demo_4_MonoMVSNet_report')
args = parser.parse_args()
archive, root = args.release.resolve(), args.output.resolve()
root.mkdir(parents=True, exist_ok=True)
training = json.loads((archive / 'training/result.json').read_text())
test = json.loads((archive / 'test/result.json').read_text())
official = json.loads((archive / 'test/official_metrics.json').read_text())
tuned = json.loads((archive / 'test/fine_tuned_metrics.json').read_text())
selection = json.loads((archive / 'training/pilot_selection.json').read_text())
manifest = json.loads((archive / 'training/manifest.json').read_text())
checkpoint = json.loads((archive / 'checkpoint.json').read_text())
frozen = json.loads((archive / 'test/frozen_manifest.json').read_text())

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

assert test['status'] == training['status'] == 'completed'
assert test['test_scans'] == 56 and test['views_per_model'] == 2016
assert checkpoint['sha256'] == frozen['fine_tuned_sha256'] == training['sha256']
assert sha(archive / 'training/manifest.json') == frozen['training_manifest_sha256']
for filename, key in [('train_monomvsnet_thuman.py', 'trainer_sha256'),
                      ('train_casdiffmvs_thuman.py', 'data_loader_sha256')]:
    assert sha(ROOT / 'core_pipeline/experiments' / filename) == manifest[key]
groups = {name:set(json.loads((archive / 'splits' / (name+'.json')).read_text()))
          for name in ('train', 'validation', 'test')}
assert [len(groups[name]) for name in ('train','validation','test')] == [441,56,56]
assert all(groups[a].isdisjoint(groups[b]) for a,b in
           [('train','validation'),('train','test'),('validation','test')])
assert set(manifest['training_capture_hashes']) == groups['train']
assert set(manifest['validation_capture_hashes']) == groups['validation']
assert sha(archive / 'input_capture_checksums.json') == manifest['capture_receipt_sha256']
for name in groups:
    assert sha(archive / 'splits' / (name+'.json')) == manifest['split_sha256'][name]
for name, report in [('official',official),('fine_tuned',tuned)]:
    assert set(report['by_scan']) == groups['test']
    assert len(report['per_view']) == len({(r['scan'],r['reference']) for r in report['per_view']}) == 2016
    assert report['overall']['valid_fraction'] == 1.
    assert report['overall'] == test[name]
    assert all(np.isfinite(r['absrel']) for r in report['per_view'])
checksums = archive / 'artifact_checksums.json'
if checksums.exists():
    for name, digest in json.loads(checksums.read_text())['files'].items():
        assert sha(archive / name) == digest, name
keys = ['absrel', 'contour_absrel', 'interior_absrel']
for report in (official, tuned):
    for key in report['overall']:
        mean = float(np.mean([scan[key] for scan in report['by_scan'].values()]))
        assert np.isclose(mean, report['overall'][key], rtol=1e-12, atol=1e-12)
rows = []
for scan in sorted(official['by_scan']):
    row = {'scan': scan}
    for key in keys:
        before, after = official['by_scan'][scan][key], tuned['by_scan'][scan][key]
        row.update({f'official_{key}': before, f'fine_tuned_{key}': after,
                    f'reduction_pct_{key}': 100 * (1-after/before)})
    rows.append(row)
with (root / 'test_by_scan.csv').open('w', encoding='utf-8', newline='') as out:
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = dict(test=test, improved_scans={key:sum(row[f'reduction_pct_{key}']>0 for row in rows) for key in keys},
               selected_variant=selection['selected'], selected_checkpoint=checkpoint['file'],
               selected_from=checkpoint['selected_from'], validation=training['validation']['overall'],
               source_sha256=manifest['source_checkpoint_sha256'], checkpoint_sha256=training['sha256'])
history_path = archive / 'training/full_history.json'
history = json.loads(history_path.read_text()) if history_path.exists() else []
summary['last_full_update'] = history[-1]['update'] if history else None
(root / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
x = np.arange(3)
axes[0].bar(x-.18, [test['official'][key]*100 for key in keys], .36, label='Official', color='#8996a5')
axes[0].bar(x+.18, [test['fine_tuned'][key]*100 for key in keys], .36, label='Fine-tuned', color='#237a75')
axes[0].set_xticks(x, ['Overall', 'Contour', 'Interior'])
axes[0].set_ylabel('AbsRel (%)')
axes[0].set_title('Independent test, 56 scans')
axes[0].legend(frameon=False)
for i, key in enumerate(keys):
    height = max(test['official'][key], test['fine_tuned'][key])*100
    axes[0].text(i, height*1.04, f"{test['relative_reduction_pct'][key]:.1f}% reduction", ha='center', fontsize=9)
axes[0].set_ylim(0, max(test['official'][k]*100 for k in keys)*1.22)
if history:
    for key, label in zip(keys, ['Overall', 'Contour', 'Interior']):
        axes[1].plot([h['update'] for h in history], [h['metrics']['overall'][key]*100 for h in history], marker='.', label=label)
    axes[1].set_xlabel('Optimizer update in full training')
    axes[1].set_ylabel('Validation AbsRel (%)')
    axes[1].set_title('Full validation history')
    axes[1].legend(frameon=False)
fig.savefig(root / 'training_results.png', dpi=180)
print(json.dumps({key: summary[key] for key in ('improved_scans', 'last_full_update', 'checkpoint_sha256')}, indent=2))
