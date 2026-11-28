"""Validate the archived demo_3_MVSA run and reproduce its summary and figures."""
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


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, default=ROOT/'results/demo_3_MVSA')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/demo_3_MVSA_report')
    args = parser.parse_args()
    release, output = args.release, args.output
    output.mkdir(parents=True, exist_ok=True)
    training = read(release/'training/result.json')
    manifest = read(release/'training/manifest.json')
    result = read(release/'test/result.json')
    frozen = read(release/'test/frozen_manifest.json')
    assert training['status'] == result['status'] == 'completed'
    assert result['frozen'] == frozen
    assert training['sha256'] == frozen['fine_tuned_sha256']
    assert training['export_strict_load_verified'] and training['export_predictions_verified']
    assert frozen['training_manifest_sha256'] == sha(release/'training/manifest.json')
    assert frozen['trainer_sha256'] == manifest['trainer_sha256']
    assert frozen['reference_views'] == 2016 and not result['test_used_for_model_selection']
    for relative, digest in {
        'core_pipeline/experiments/train_mvsa_thuman.py': manifest['trainer_sha256'],
        'core_pipeline/experiments/evaluate_mvsa_thuman.py': frozen['evaluator_sha256'],
        **{'core_pipeline/'+('' if name=='hero.py' else 'experiments/')+name: digest
           for name, digest in manifest['helper_sha256'].items()},
    }.items():
        assert sha(ROOT/relative) == digest, f'Frozen source mismatch: {relative}'
    groups = {}
    for name, checksum in manifest['split_sha256'].items():
        path = release/'splits'/(name+'.json')
        assert sha(path) == checksum
        groups[name] = read(path)
        assert groups[name] == manifest['splits'][name]
    assert [len(groups[k]) for k in ['train','validation','test']] == [441,56,56]
    assert sum(map(len,groups.values())) == len(set().union(*map(set,groups.values()))) == 553
    expected = set(groups['test'])
    assert frozen['split_sha256'] == manifest['split_sha256']
    captures = read(release/'input_capture_checksums.json')['capture_metadata_sha256']
    for group, key in [('train','training_capture_hashes'),('validation','validation_capture_hashes')]:
        assert manifest[key] == {scan: captures[scan] for scan in groups[group]}
    for name in ['official','fine_tuned']:
        score = result[name]
        assert set(score['by_scan']) == expected and score['reference_views'] == 2016
        assert score == read(release/'test'/(name+'_metrics.json'))
        for key, value in score['overall'].items():
            values = [row[key] for row in score['by_scan'].values()]
            assert np.isfinite(values).all() and np.isclose(np.mean(values), value, rtol=1e-12)
    official, final = result['official']['overall'], result['fine_tuned']['overall']
    keys = ['absrel','contour_absrel','interior_absrel']
    reductions = {key: 100*(1-final[key]/official[key]) for key in keys}
    for key in keys:
        assert np.isclose(reductions[key],result['relative_reduction_pct'][key],rtol=1e-12)
    improved = {key: sum(result['fine_tuned']['by_scan'][scan][key] < result['official']['by_scan'][scan][key]
                         for scan in expected) for key in keys}
    summary = dict(status='completed', test_scans=56, reference_views=2016,
        width_height=[768,1024], sources_per_reference=4, selected_variant=training['variant'],
        official=official, fine_tuned=final, relative_reduction_pct=reductions,
        improved_scans=improved, within_1pct_gain_percentage_points=100*(final['within_1pct']-official['within_1pct']),
        checkpoint_sha256=training['sha256'], test_used_for_model_selection=False,
        scope='Calibrated synthetic camera-Z depth; no test mesh or real-photo evaluation',
        identity_scope='Disjoint scan IDs; real-person identity mapping unavailable')
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    with (output/'by_scan.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['scan',*[name+'_'+key for key in keys for name in ['official','fine_tuned','reduction_pct']]])
        for scan in sorted(expected):
            before, after = (result[name]['by_scan'][scan] for name in ['official','fine_tuned'])
            writer.writerow([scan,*[value for key in keys for value in
                [before[key],after[key],100*(1-after[key]/before[key])]]])
    lines=['demo_3_MVSA: independent 56-scan test','',
        'Metric | Official | Fine-tuned | Relative reduction']
    lines += [f'{key} | {official[key]:.9f} | {final[key]:.9f} | {reductions[key]:.2f}%' for key in keys]
    lines += ['',f'Within 1%: {official["within_1pct"]:.4%} -> {final["within_1pct"]:.4%}',
        f'Improved scans: {improved}', 'Metrics are scan-macro averages; contour is the foreground inner 5px band.']
    (output/'report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig, axes = plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={'width_ratios':[1,1.6]},layout='constrained')
    colors=['#74869b','#138a79']
    positions=np.arange(3)
    for offset,name,label,color in [(-.18,'official','Official Hero',colors[0]),(.18,'fine_tuned','Fine-tuned MVSA',colors[1])]:
        axes[0].bar(positions+offset,[result[name]['overall'][key] for key in keys],width=.36,label=label,color=color)
    axes[0].set(xticks=positions,xticklabels=['Overall','Contour','Interior'],ylabel='AbsRel (lower is better)',title='Independent test: scan-macro error')
    axes[0].legend(frameon=False)
    scans=sorted(expected)
    for name,label,color in [('official','Official Hero',colors[0]),('fine_tuned','Fine-tuned MVSA',colors[1])]:
        axes[1].plot(range(len(scans)),[result[name]['by_scan'][scan]['absrel'] for scan in scans],marker='o',ms=2.6,lw=1,label=label,color=color)
    ticks=np.linspace(0,len(scans)-1,8,dtype=int)
    axes[1].set(xticks=ticks,xticklabels=[scans[i] for i in ticks],xlabel='Test scan ID',ylabel='Overall AbsRel',title='All 56 held-out scans')
    for ax in axes:
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    for extension in ['png','svg']:
        fig.savefig(output/('test_comparison.'+extension),dpi=180)
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
